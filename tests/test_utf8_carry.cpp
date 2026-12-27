// i#1744: Utf8Carry joins token texts into whole UTF-8 characters, so a
// streamed reply never splits one into U+FFFD.
#include <string>
#include <string_view>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/tok/utf8_carry.hpp"

using locus::tok::Utf8Carry;

namespace {

/** Pushes each piece and returns what came out of each push. */
std::vector<std::string> feed(Utf8Carry& c,
                              const std::vector<std::string>& pieces) {
    std::vector<std::string> out;
    for (const auto& p : pieces) {
        out.push_back(c.push(p));
    }
    return out;
}

}  // namespace

TEST_CASE("Utf8Carry passes ASCII and whole characters at once", "[utf8]") {
    Utf8Carry c;
    CHECK(c.push("hello") == "hello");
    CHECK(c.push("\xC3\xA9") == "\xC3\xA9");          // e acute
    CHECK(c.push("\xE4\xB8\xAD!") == "\xE4\xB8\xAD!");  // a CJK char
    CHECK(c.push("") == "");
    CHECK(c.empty());
    CHECK(c.flush() == "");
}

TEST_CASE("Utf8Carry joins 2 and 3 and 4 byte characters split anywhere",
          "[utf8]") {
    // e acute, a CJK character, an emoji, each after an ASCII byte.
    for (const std::string ch :
         {"\xC3\xA9", "\xE4\xB8\xAD", "\xF0\x9F\x98\x80"}) {
        const std::string text = "a" + ch + "b";
        // Every split into two pieces, then one byte a piece.
        for (std::size_t cut = 0; cut <= text.size(); ++cut) {
            INFO("char of " << ch.size() << " bytes, cut at " << cut);
            Utf8Carry c;
            const std::string first = c.push(text.substr(0, cut));
            // The first piece never ends inside the character.
            if (cut > 1 && cut < 1 + ch.size()) {
                CHECK(first == "a");
            } else {
                CHECK(first == text.substr(0, cut));
            }
            // push before flush: in one + chain their order is
            // unspecified (GCC runs flush first).
            const std::string second = c.push(text.substr(cut));
            const std::string tail = c.flush();
            CHECK(first + second + tail == text);
        }
        Utf8Carry c;
        std::string joined;
        for (char b : text) {
            const std::string out = c.push(std::string_view(&b, 1));
            // Each push gives whole characters or nothing.
            CHECK((out.empty() || out == "a" || out == ch || out == "b"));
            joined += out;
        }
        CHECK(c.empty());
        CHECK(joined == text);
    }
}

TEST_CASE("Utf8Carry releases bytes that cannot form a character",
          "[utf8]") {
    SECTION("a stray continuation byte passes through") {
        Utf8Carry c;
        CHECK(c.push("\x80") == "\x80");
        CHECK(c.push("a\xBF") == "a\xBF");
        CHECK(c.empty());
    }
    SECTION("a byte that is never a lead passes through") {
        Utf8Carry c;
        for (const std::string b : {"\xC0", "\xC1", "\xF5", "\xFF"}) {
            CHECK(c.push(b) == b);
        }
        CHECK(c.empty());
    }
    SECTION("a lead then a non-continuation releases both at once") {
        // E3 starts a 3-byte character, but "A" cannot continue it: E3
        // goes out now (the JSON dump makes it U+FFFD) and "A" is not
        // held behind it.
        Utf8Carry c;
        CHECK(c.push("\xE3") == "");
        CHECK(c.push("A") == "\xE3" "A");
        CHECK(c.empty());
        CHECK(c.push("\xE3\x81") == "");
        CHECK(c.push("A") == "\xE3\x81" "A");
        CHECK(c.empty());
    }
    SECTION("a lead after an unfinished one releases the first") {
        // The second E4 starts a character of its own: the first, never
        // finished, goes out; the second waits for its last byte.
        Utf8Carry c;
        CHECK(feed(c, {"\xE4", "\xE4\xB8", "\xAD"}) ==
              std::vector<std::string>{"", "\xE4", "\xE4\xB8\xAD"});
        CHECK(c.empty());
    }
}

TEST_CASE("Utf8Carry flushes an unfinished tail", "[utf8]") {
    Utf8Carry c;
    CHECK(c.push("ok \xF0\x9F\x98") == "ok ");
    CHECK_FALSE(c.empty());
    CHECK(c.flush() == "\xF0\x9F\x98");
    CHECK(c.empty());
    CHECK(c.flush() == "");
    // It holds at most 3 bytes: a 4-byte lead with 3 continuations is
    // whole.
    CHECK(c.push("\xF0\x9F\x98\x80") == "\xF0\x9F\x98\x80");
}
