#pragma once

// The router's request-body helpers on a parsed body (i#1699): handle()
// parses each body once and passes the json to these. Kept out of
// router.hpp, which tools include without the vendored json path.

#include <optional>
#include <string>
#include <string_view>

#include "json.hpp"
#include "locus/router/router.hpp"

namespace locus::router {

/**
 * Parses a request body as the router does: an empty body gives null,
 * a malformed or too deep one a discarded value
 * (http::parse_json_or_discarded). Counted for body_parses().
 * @param body The raw body.
 */
nlohmann::json parse_body(std::string_view body);

/**
 * classify() on a body parse_body() gave.
 * @param path The request path.
 * @param body The parsed body; only an object is read.
 * @returns nullopt for a path the router does not proxy.
 */
std::optional<Route> classify(std::string_view path,
                              const nlohmann::json& body);

/**
 * session_key() on a body parse_body() gave.
 * @param header The X-Session-Id header ("" when absent).
 * @param body The parsed body; anything but an object gives "" (unless
 *     the header is set).
 */
std::string session_key(std::string_view header, const nlohmann::json& body);

}  // namespace locus::router
