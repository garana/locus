#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "gguf_builder.hpp"

using locus::gguf::Error;
using locus::gguf::TensorInfo;
using locus::gguf::GgufFile;
using locus::gguf::TensorType;

namespace {

/** A minimal well-formed image: 1 metadata key, 1 f32 2x2 tensor. */
GgufBuilder valid_image() {
    GgufBuilder b;
    const std::uint64_t dims[] = {2, 2};
    b.header(1, 1)
        .kv_string("general.architecture", "llama")
        .tensor("weight", dims, 0 /* F32 */, 0)
        .pad()
        .zeros(16);
    return b;
}

}  // namespace

TEST_CASE("parses a minimal valid file", "[gguf]") {
    auto b = valid_image();
    auto g = GgufFile::parse(b.bytes());

    REQUIRE(g.version() == 3);
    REQUIRE(g.get_string("general.architecture") == "llama");
    REQUIRE(g.tensors().size() == 1);

    const auto* t = g.find_tensor("weight");
    REQUIRE(t != nullptr);
    REQUIRE(t->type == TensorType::kF32);
    REQUIRE(t->nelements() == 4);
    REQUIRE(t->nbytes == 16);
    REQUIRE(g.tensor_data(*t).size() == 16);
    REQUIRE(g.find_tensor("nope") == nullptr);
}

TEST_CASE("metadata accessors are type-safe", "[gguf]") {
    GgufBuilder b;
    const float scores[] = {1.0f, -2.5f};
    b.header(0, 3)
        .kv_u32("n", 7)
        .kv_bool("flag", true)
        .kv_f32_array("scores", scores);
    auto g = GgufFile::parse(b.bytes());

    REQUIRE(g.get_uint("n") == 7);
    REQUIRE(g.get_bool("flag") == true);
    REQUIRE(g.get_string("n") == std::nullopt);  // wrong type
    REQUIRE(g.get_uint("missing") == std::nullopt);

    const auto* arr = g.get_array("scores");
    REQUIRE(arr != nullptr);
    REQUIRE(arr->size() == 2);
    REQUIRE((*arr)[1].f == -2.5);
}

// i#1717: the loaders' required 32-bit keys. A uint64 of 2^32 + 8 was
// cast down to 8 by their own readers; need_u32 refuses it, and a
// missing key, a value outside [lo, hi] or a negative int all throw an
// Error that names the key.
TEST_CASE("need_u32 reads a required key in range or names it",
          "[gguf]") {
    GgufBuilder b;
    b.header(0, 5)
        .kv_u32("n", 7)
        .kv_u32("zero", 0)
        .kv_string("text", "7");
    b.str("wide").u32(10 /* kUint64 */).u64((std::uint64_t{1} << 32) + 8);
    b.str("neg").u32(5 /* kInt32 */).u32(static_cast<std::uint32_t>(-3));
    const auto g = GgufFile::parse(b.bytes());
    using Catch::Matchers::ContainsSubstring;
    CHECK(g.need_u32("n") == 7);
    CHECK(g.need_u32("n", 7, 7) == 7);
    CHECK(g.need_u32("zero") == 0);
    CHECK_THROWS_WITH(g.need_u32("missing"), ContainsSubstring("missing"));
    CHECK_THROWS_WITH(g.need_u32("zero", 1), ContainsSubstring("zero"));
    CHECK_THROWS_WITH(g.need_u32("n", 1, 6), ContainsSubstring("n is 7"));
    CHECK_THROWS_WITH(g.need_u32("wide"), ContainsSubstring("4294967304"));
    CHECK_THROWS_AS(g.need_u32("neg"), Error);
    CHECK_THROWS_AS(g.need_u32("text"), Error);
}

TEST_CASE("oversized metadata array is rejected (not amplified)",
          "[gguf]") {
    // #60-4: each array element is materialized as a heavyweight
    // Value, so a large primitive array amplifies a modest file into
    // GBs of RAM at parse. A count over the cap must be rejected up
    // front. The bytes ARE present here (uint8 array with `count`
    // bytes), so this is the amplification path, not a mere EOF --
    // pre-fix it allocated ~1M Values (~100MB+) and parsed fine.
    const std::uint64_t count = (1u << 20) + 1;  // > ParseLimits default
    GgufBuilder b;
    b.header(0, 1);
    b.str("big.array")   // key
        .u32(9)          // ValueType::kArray
        .u32(0)          // element type: kUint8
        .u64(count)      // declared element count
        .zeros(count);   // backing bytes (so it is not an EOF)
    REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
}

// i#1700: the per-array cap alone let many capped arrays add up (300
// arrays of 1M uint8 elements: about 30 GB of Values from 300 MB of
// metadata). A total over all arrays, nested ones included, is capped
// too; small limits here keep the test light.
TEST_CASE("metadata arrays are capped in total and one by one",
          "[gguf]") {
    // n uint8 arrays of 10 elements each, plus a 2 x 3 nested array.
    const auto image = [](int n) {
        GgufBuilder b;
        b.header(0, static_cast<std::uint64_t>(n) + 1);
        for (int a = 0; a < n; ++a) {
            b.str("a" + std::to_string(a)).u32(9).u32(0).u64(10).zeros(10);
        }
        b.str("nested").u32(9).u32(9).u64(2);  // 2 arrays of uint8 x 3
        for (int a = 0; a < 2; ++a) b.u32(0).u64(3).zeros(3);
        auto span = b.bytes();
        return std::vector<std::byte>(span.begin(), span.end());
    };
    const locus::gguf::ParseLimits lim{.array_elems = 10,
                                       .total_array_elems = 48};
    // 4 x 10 + 2 + 2 x 3 = 48 elements: exactly the cap.
    const auto at_cap = image(4);
    const auto g = GgufFile::parse(at_cap, lim);
    REQUIRE(g.get_array("a3") != nullptr);
    REQUIRE(g.get_array("nested")->size() == 2);
    // One more array of 10: past the total, each array still under its
    // own cap.
    const auto over = image(5);
    CHECK_THROWS_WITH(GgufFile::parse(over, lim),
                      Catch::Matchers::ContainsSubstring("in all"));
    // The default caps take the same file.
    CHECK(GgufFile::parse(over).get_array("a4")->size() == 10);
}

TEST_CASE("hostile images throw instead of crashing", "[gguf]") {
    SECTION("empty file") {
        REQUIRE_THROWS_AS(GgufFile::parse({}), Error);
    }
    SECTION("bad magic") {
        GgufBuilder b;
        b.u32(0xdeadbeef).u32(3).u64(0).u64(0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("unsupported version") {
        GgufBuilder b;
        b.u32(0x46554747).u32(1).u64(0).u64(0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("truncated header") {
        GgufBuilder b;
        b.u32(0x46554747).u32(3).u32(0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("string length exceeding file size") {
        GgufBuilder b;
        b.header(0, 1).u64(~0ull);  // key length: 2^64-1
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("declared kv count far beyond file size") {
        GgufBuilder b;
        b.header(0, ~0ull);  // alloc-bomb attempt
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("array alloc bomb") {
        GgufBuilder b;
        b.header(0, 1).str("k").u32(9).u32(6).u64(~0ull);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("unknown value type") {
        GgufBuilder b;
        b.header(0, 1).str("k").u32(99).u32(0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("array nesting too deep") {
        GgufBuilder b;
        b.header(0, 1).str("k").u32(9);
        for (int i = 0; i < 20; ++i) {
            b.u32(9).u64(1);  // array of arrays of ...
        }
        b.u32(6).u64(0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("duplicate metadata key") {
        GgufBuilder b;
        b.header(0, 2).kv_u32("k", 1).kv_u32("k", 2);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("non-power-of-two alignment") {
        GgufBuilder b;
        b.header(0, 1).kv_u32("general.alignment", 3);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
}

TEST_CASE("split models stitch tensors across shards", "[gguf]") {
    namespace fs = std::filesystem;
    const fs::path dir =
        fs::temp_directory_path() / "locus-split-test";
    fs::create_directories(dir);
    auto write = [&](const char* name,
                     std::span<const std::byte> bytes) {
        std::ofstream f(dir / name, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    };

    // Shard 1: metadata only, declares the split.
    GgufBuilder s1;
    s1.header(0, 3)
        .kv_string("general.architecture", "llama")
        .kv_u32("split.no", 0)
        .kv_u32("split.count", 2);
    write("m-00001-of-00002.gguf", s1.bytes());

    // Shard 2: carries one tensor.
    GgufBuilder s2;
    const std::uint64_t dims[] = {2, 2};
    s2.header(1, 1)
        .kv_u32("split.no", 1)
        .tensor("weight", dims, 0 /* F32 */, 0)
        .pad()
        .zeros(16);
    write("m-00002-of-00002.gguf", s2.bytes());

    auto g = GgufFile::open(
        (dir / "m-00001-of-00002.gguf").string());
    REQUIRE(g.total_tensor_count() == 1);
    REQUIRE(g.tensors().empty());  // own tensors only
    const auto* t = g.find_tensor("weight");
    REQUIRE(t != nullptr);
    REQUIRE(g.tensor_data(*t).size() == 16);

    // A foreign descriptor is rejected, not misread.
    TensorInfo fake = *t;
    REQUIRE_THROWS_AS(g.tensor_data(fake), Error);

    // A missing sibling shard fails loudly.
    fs::remove(dir / "m-00002-of-00002.gguf");
    REQUIRE_THROWS(GgufFile::open(
        (dir / "m-00001-of-00002.gguf").string()));
    fs::remove_all(dir);
}

TEST_CASE("hostile tensor tables throw", "[gguf]") {
    const std::uint64_t d22[] = {2, 2};

    SECTION("rank out of range") {
        GgufBuilder b;
        const std::uint64_t dims[] = {1, 1, 1, 1, 1};
        b.header(1, 0).tensor("t", dims, 0, 0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("zero-sized dimension") {
        GgufBuilder b;
        const std::uint64_t dims[] = {0, 2};
        b.header(1, 0).tensor("t", dims, 0, 0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("dimension product overflows") {
        GgufBuilder b;
        const std::uint64_t dims[] = {1ull << 40, 1ull << 40};
        b.header(1, 0).tensor("t", dims, 0, 0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("unsupported tensor data type") {
        GgufBuilder b;
        b.header(1, 0).tensor("t", d22, 999, 0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("row not a multiple of the quant block") {
        GgufBuilder b;
        const std::uint64_t dims[] = {33, 1};
        b.header(1, 0).tensor("t", dims, 2 /* Q4_0 */, 0);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("unaligned tensor offset") {
        GgufBuilder b;
        b.header(1, 0).tensor("t", d22, 0, 7).pad().zeros(64);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("tensor extends past end of file") {
        GgufBuilder b;
        b.header(1, 0).tensor("t", d22, 0, 0).pad().zeros(8);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("offset + size overflows") {
        GgufBuilder b;
        b.header(1, 0)
            .tensor("t", d22, 0, ~0ull & ~31ull)
            .pad()
            .zeros(64);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
    SECTION("duplicate tensor name") {
        GgufBuilder b;
        b.header(2, 0)
            .tensor("t", d22, 0, 0)
            .tensor("t", d22, 0, 0)
            .pad()
            .zeros(32);
        REQUIRE_THROWS_AS(GgufFile::parse(b.bytes()), Error);
    }
}
