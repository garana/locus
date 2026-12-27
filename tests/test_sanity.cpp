#include <string>
#include <string_view>

#include "catch_amalgamated.hpp"
#include "locus/version.hpp"

TEST_CASE("version string is populated", "[sanity]") {
    REQUIRE(std::string_view(locus::kVersion) == "0.1.0");
}

// Catch2 reads a comma in a test-spec filter as OR, so a test whose
// name holds a comma cannot be run by its name.
TEST_CASE("no registered test name holds a comma", "[catch]") {
    auto const& infos =
        Catch::getRegistryHub().getTestCaseRegistry().getAllInfos();
    REQUIRE_FALSE(infos.empty());
    std::string offenders;
    for (auto const* info : infos) {
        if (info->name.find(',') != std::string::npos) {
            offenders += info->name + "\n";
        }
    }
    INFO("test names that hold a comma:\n" << offenders);
    REQUIRE(offenders.empty());
}
