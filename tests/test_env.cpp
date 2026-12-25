#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

#include "catch_amalgamated.hpp"
#include "locus/sys/env.hpp"

using locus::sys::env_flag;
using locus::sys::env_str;
using locus::sys::env_u64;

namespace {

/** The test's own variable: set for one scope, unset after. */
constexpr const char* kName = "LOCUS_TEST_ENV_HELPER";

struct SetEnv {
    explicit SetEnv(const char* value) { ::setenv(kName, value, 1); }
    ~SetEnv() { ::unsetenv(kName); }
    SetEnv(const SetEnv&) = delete;
    SetEnv& operator=(const SetEnv&) = delete;
};

}  // namespace

TEST_CASE("env_flag: unset gives the default", "[env]") {
    ::unsetenv(kName);
    CHECK_FALSE(env_flag(kName, false));
    CHECK(env_flag(kName, true));
}

TEST_CASE("env_flag: the off forms are off, any case", "[env]") {
    for (const char* v : {"", "0", "false", "FALSE", "False", "off", "OFF",
                          "no", "No"}) {
        CAPTURE(v);
        SetEnv e(v);
        CHECK_FALSE(env_flag(kName, false));
        CHECK_FALSE(env_flag(kName, true));
    }
}

TEST_CASE("env_flag: any other value is on", "[env]") {
    for (const char* v : {"1", "2", "yes", "true", "on", "00", " 0", "x"}) {
        CAPTURE(v);
        SetEnv e(v);
        CHECK(env_flag(kName, false));
        CHECK(env_flag(kName, true));
    }
}

TEST_CASE("env_flag: read at each call", "[env]") {
    {
        SetEnv e("1");
        CHECK(env_flag(kName, false));
    }
    CHECK_FALSE(env_flag(kName, false));
}

TEST_CASE("env_u64: whole decimal numbers only", "[env]") {
    ::unsetenv(kName);
    CHECK(env_u64(kName, 7) == 7);
    const struct {
        const char* v;
        std::uint64_t want;
    } cases[] = {{"12", 12},
                 {"0", 0},
                 {"012", 12},
                 {"18446744073709551615", UINT64_MAX},
                 {"", 7},
                 {"-1", 7},
                 {"1x", 7},
                 {"0x10", 7},
                 {" 3", 7},
                 {"3 ", 7},
                 {"18446744073709551616", 7}};
    for (const auto& c : cases) {
        CAPTURE(c.v);
        SetEnv e(c.v);
        CHECK(env_u64(kName, 7) == c.want);
    }
}

TEST_CASE("env_str: unset is nullopt, empty is kept", "[env]") {
    ::unsetenv(kName);
    CHECK_FALSE(env_str(kName).has_value());
    {
        SetEnv e("");
        REQUIRE(env_str(kName).has_value());
        CHECK(env_str(kName)->empty());
    }
    {
        SetEnv e("metal");
        CHECK(env_str(kName) == std::optional<std::string>("metal"));
    }
}
