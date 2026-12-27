#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <regex>
#include <set>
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

TEST_CASE("env_flag: the off forms are off (any case)", "[env]") {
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

TEST_CASE("docs/ENV.md lists every LOCUS_ variable the code names",
          "[env]") {
    namespace fs = std::filesystem;
    const fs::path root(LOCUS_SOURCE_DIR);
    // Every "LOCUS_..." string literal in src/ and tools/: the names the
    // helpers read, and the lists that pass a name on.
    const std::regex lit("\"(LOCUS_[A-Z0-9_]+)\"");
    std::set<std::string> in_code;
    for (const char* sub : {"src", "tools"}) {
        for (const auto& e : fs::recursive_directory_iterator(root / sub)) {
            const std::string ext = e.path().extension().string();
            if (!e.is_regular_file() ||
                (ext != ".cpp" && ext != ".hpp" && ext != ".mm" &&
                 ext != ".cu" && ext != ".cuh" && ext != ".h")) {
                continue;
            }
            std::ifstream in(e.path());
            const std::string text((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
            for (std::sregex_iterator m(text.begin(), text.end(), lit), end;
                 m != end; ++m) {
                in_code.insert((*m)[1].str());
            }
        }
    }
    // The table's rows: "| LOCUS_NAME ...".
    std::ifstream doc(root / "docs" / "ENV.md");
    REQUIRE(doc.good());
    const std::regex row("^\\| (LOCUS_[A-Z0-9_]+) ");
    std::set<std::string> in_doc;
    for (std::string line; std::getline(doc, line);) {
        std::smatch m;
        if (std::regex_search(line, m, row)) {
            in_doc.insert(m[1].str());
        }
    }
    REQUIRE(in_code.size() > 50);
    for (const auto& name : in_code) {
        CAPTURE(name);
        CHECK(in_doc.count(name) == 1);
    }
    for (const auto& name : in_doc) {
        CAPTURE(name);
        CHECK(in_code.count(name) == 1);  // no row for a gone variable
    }
}

TEST_CASE("env_str: unset is nullopt; empty is kept", "[env]") {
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
