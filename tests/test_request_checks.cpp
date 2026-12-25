#include "locus/server/request_checks.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "catch_amalgamated.hpp"
#include "json.hpp"

using namespace locus::server;
using nlohmann::json;

namespace {

/** @returns What `f` throws as std::invalid_argument, or "" if nothing. */
template <typename F>
std::string message_of(F f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

}  // namespace

// i#1030: the output limit the generation endpoints share.
TEST_CASE("read_count clamps a positive limit and refuses the rest",
          "[server][request]") {
    // Parsed from text, as a request body is: a positive number is then
    // unsigned (a C++ literal 5 would be a signed one).
    const auto body = [](const char* s) { return json::parse(s); };
    CHECK(read_count(json::object(), "max_tokens", 100, 7) == 7);
    CHECK(read_count(body(R"({"max_tokens": 5})"), "max_tokens", 100, 7) ==
          5);
    CHECK(read_count(body(R"({"max_tokens": 500})"), "max_tokens", 100, 7) ==
          100);
    for (const char* bad : {"0", "-3", "1.5", "\"5\"", "null"}) {
        INFO(bad);
        const json b = body((std::string(R"({"max_tokens": )") + bad + "}")
                                .c_str());
        CHECK(message_of([&] { read_count(b, "max_tokens", 100, 7); }) ==
              "max_tokens must be a positive integer");
    }
}

// i#1030: the image and video endpoints' common checks. An optional
// field stays empty when absent: Qwen-Image-Edit runs true CFG when its
// negative_prompt is set, even to "".
TEST_CASE("the image request checks give one message per error",
          "[server][request]") {
    CHECK(body_string(json::object(), "size").empty());
    CHECK(body_string(json{{"size", "512x512"}}, "size") == "512x512");
    CHECK(message_of([] { body_string(json{{"size", 512}}, "size"); }) ==
          "size must be a string");

    CHECK_FALSE(body_optional_string(json::object(), "negative_prompt"));
    const auto empty =
        body_optional_string(json{{"negative_prompt", ""}}, "negative_prompt");
    REQUIRE(empty.has_value());
    CHECK(empty->empty());
    CHECK(message_of([] {
              body_optional_string(json{{"negative_prompt", 1}},
                                   "negative_prompt");
          }) == "negative_prompt must be a string");

    CHECK(require_prompt(json{{"prompt", "a cat"}}) == "a cat");
    CHECK(message_of([] { require_prompt(json::object()); }) ==
          "prompt must be a non-empty string");
    CHECK(message_of([] { require_prompt(json{{"prompt", ""}}); }) ==
          "prompt must be a non-empty string");
    CHECK(message_of([] { require_prompt(json{{"prompt", 3}}); }) ==
          "prompt must be a string");

    CHECK(message_of([] { require_one_image(json::object()); }).empty());
    CHECK(message_of([] { require_one_image(json{{"n", 1}}); }).empty());
    CHECK(message_of([] { require_one_image(json{{"n", 2}}); }) ==
          "n must be 1");
    CHECK(message_of([] { require_one_image(json{{"n", "1"}}); }) ==
          "n must be 1");

    CHECK(message_of([] { require_b64_json(json::object()); }).empty());
    CHECK(message_of([] {
              require_b64_json(json{{"response_format", "b64_json"}});
          }).empty());
    CHECK(message_of([] {
              require_b64_json(json{{"response_format", "url"}});
          }) == "response_format must be b64_json");
    CHECK(message_of([] {
              require_b64_json(json{{"response_format", 1}});
          }) == "response_format must be a string");
}

// i#1760: the image routes' shared readers keep the types and messages
// of the copies they replace.
TEST_CASE("read_steps takes only a JSON integer in range", "[server]") {
    std::uint32_t steps = 7;
    read_steps(json::object(), 1, 50, steps);
    CHECK(steps == 7);  // absent: left alone
    read_steps(json{{"steps", 20}}, 1, 50, steps);
    CHECK(steps == 20);
    const std::string msg = "steps must be an integer from 1 to 50";
    for (const json& bad : {json(20.0), json("20"), json(0), json(51),
                            json(-1), json(nullptr)}) {
        INFO(bad.dump());
        CHECK(message_of([&] {
                  read_steps(json{{"steps", bad}}, 1, 50, steps);
              }) == msg);
    }
    CHECK(steps == 20);
    CHECK(message_of([&] {
              read_steps(json{{"steps", 1}}, 2, 100, steps);
          }) == "steps must be an integer from 2 to 100");
}

TEST_CASE("read_guidance takes any finite number up to its cap",
          "[server]") {
    float g = 4.5f;
    read_guidance(json::object(), g);
    CHECK(g == 4.5f);
    read_guidance(json{{"guidance_scale", 7}}, g);
    CHECK(g == 7.0f);
    read_guidance(json{{"guidance_scale", 7.5}}, g);
    CHECK(g == 7.5f);
    read_guidance(json{{"guidance_scale", 20}}, g, 20);
    CHECK(g == 20.0f);
    CHECK(message_of([&] {
              read_guidance(json{{"guidance_scale", "7"}}, g);
          }) == "guidance_scale must be a number");
    for (const json& bad : {json(-1), json(100.5), json(1e300)}) {
        INFO(bad.dump());
        CHECK(message_of([&] {
                  read_guidance(json{{"guidance_scale", bad}}, g);
              }) == "guidance_scale must be from 0 to 100");
    }
    CHECK(message_of([&] {
              read_guidance(json{{"guidance_scale", 20.5}}, g, 20);
          }) == "guidance_scale must be from 0 to 20");
    CHECK(g == 20.0f);
}

TEST_CASE("check_size keeps each model's rule at 1000x1000", "[server]") {
    // Qwen-Image: any side, the pipeline floors it to 16.
    CHECK(message_of([] { check_size(1000, 1000, {16, 2048}); }).empty());
    // FLUX.2 klein: multiples of 16, refused, not rounded.
    CHECK(message_of([] { check_size(1000, 1000, {64, 2048, 16}); }) ==
          "size sides must be multiples of 16 from 64 to 2048");
    // HiDream-O1: multiples of 32.
    CHECK(message_of([] { check_size(1024, 1000, {64, 2048, 32}); }) ==
          "size sides must be multiples of 32 from 64 to 2048");
    CHECK(message_of([] { check_size(64, 2048, {64, 2048, 32}); }).empty());
    CHECK(message_of([] { check_size(15, 64, {16, 2048}); }) ==
          "size sides must be from 16 to 2048");
    CHECK(message_of([] { check_size(64, 2064, {64, 2048, 16}); }) ==
          "size sides must be multiples of 16 from 64 to 2048");
}
