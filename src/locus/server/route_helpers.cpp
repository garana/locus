#include "locus/server/route_helpers.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "locus/server/errors.hpp"

namespace locus::server {

using nlohmann::json;

void set_error(http::ServerResponse& res, const std::exception& e) {
    res.status = http_status_for(e);
    const char* type =
        res.status == 400 ? "invalid_request_error" : "server_error";
    res.set_content(json{{"error", {{"message", e.what()}, {"type", type}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
}

void set_unavailable(http::ServerResponse& res, const std::string& message,
                     int retry_after_s) {
    res.status = 503;
    if (retry_after_s > 0) {
        res.set_header("Retry-After", std::to_string(retry_after_s));
    }
    res.set_content(json{{"error", {{"message", message},
                                    {"type", "server_error"}}}}
                        .dump(-1, ' ', false, kLossy),
                    "application/json");
}

float checked_float(double d, const char* key) {
    if (!std::isfinite(d) || std::fabs(d) > std::numeric_limits<float>::max()) {
        throw std::invalid_argument(std::string(key) +
                                    " must be a finite number");
    }
    return static_cast<float>(d);
}

std::uint64_t read_seed(const json& body) {
    if (!body.contains("seed")) return std::random_device{}();
    if (!body["seed"].is_number_integer()) {
        throw std::invalid_argument("seed must be an integer");
    }
    return static_cast<std::uint64_t>(body["seed"].get<std::int64_t>());
}

void vision_fail(http::ServerResponse& res, bool anthropic, int status,
                 const std::string& msg) {
    res.status = status;
    const char* type = status == 400
                           ? "invalid_request_error"
                           : (anthropic ? "api_error" : "server_error");
    const json body =
        anthropic ? json{{"type", "error"},
                         {"error", {{"type", type}, {"message", msg}}}}
                  : json{{"error", {{"message", msg}, {"type", type}}}};
    res.set_content(body.dump(-1, ' ', false, kLossy), "application/json");
}

ModelGate::Lease take_model(ModelGate& gate, http::ServerResponse& res,
                            const http::RequestContext& ctx,
                            int retry_after_s, const std::string& what,
                            bool anthropic) {
    ModelGate::Outcome out = ModelGate::Outcome::kBusy;
    auto lease = gate.acquire(ctx.client_alive, out);
    if (!lease.held()) {
        const std::string msg =
            out == ModelGate::Outcome::kGone
                ? "the client went away while waiting for the " + what +
                      " model"
                : "the " + what + " model is busy; retry later";
        vision_fail(res, anthropic, 503, msg);
        res.set_header("Retry-After", std::to_string(retry_after_s));
    }
    return lease;
}

}  // namespace locus::server
