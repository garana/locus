// image::find_parts: the shared GGUF part discovery of the image
// pipelines (R56).

#include <filesystem>
#include <fstream>
#include <string>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/part_dir.hpp"

namespace {

namespace fs = std::filesystem;
using locus::image::find_parts;
using locus::image::PartSpec;

/** A fresh empty directory under the temp folder. */
fs::path fresh_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / ("locus_parts_" + name);
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

/** Writes a tensorless GGUF of the given architecture at d / file. */
void put(const fs::path& d, const std::string& file, const std::string& arch) {
    GgufBuilder b;
    b.header(0, 1).kv_string("general.architecture", arch).pad();
    const auto bytes = b.bytes();
    std::ofstream(d / file, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

std::string error_of(const fs::path& d, std::span<const PartSpec> specs) {
    try {
        find_parts(d.string(), specs, "test", " (hint)");
    } catch (const locus::gguf::Error& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST_CASE("find_parts maps each GGUF to its part", "[image][parts]") {
    const auto d = fresh_dir("map");
    put(d, "b-dit.gguf", "flux2");
    put(d, "a-text.gguf", "llama");
    put(d, "c-vae.gguf", "autoencoder_kl");
    put(d, "d-other.gguf", "whisper");  // not a part: ignored
    std::ofstream(d / "notes.txt") << "not a gguf";
    const PartSpec specs[] = {{.arch = "qwen3", .alt = "llama"},
                              {.arch = "flux2"},
                              {.arch = "autoencoder_kl"}};
    const auto p = find_parts(d.string(), specs, "test");
    REQUIRE(p.files.size() == 3);
    REQUIRE(p.slot.size() == 3);
    for (const auto* s : p.slot) REQUIRE(s != nullptr);
    CHECK(p.slot[0]->get_string("general.architecture") == "llama");
    CHECK(p.slot[1]->get_string("general.architecture") == "flux2");
    // Paths in name order, one per opened file.
    REQUIRE(p.paths.size() == 3);
    CHECK(fs::path(p.paths[0]).filename() == "a-text.gguf");
    CHECK(fs::path(p.paths[2]).filename() == "c-vae.gguf");
    fs::remove_all(d);
}

TEST_CASE("find_parts refuses a duplicate and a missing part",
          "[image][parts]") {
    const PartSpec specs[] = {{.arch = "t5encoder"},
                              {.arch = "pixart"},
                              {.arch = "autoencoder_kl"}};
    SECTION("two files for one part") {
        const auto d = fresh_dir("dup");
        put(d, "a.gguf", "t5encoder");
        put(d, "b.gguf", "pixart");
        put(d, "c.gguf", "pixart");
        put(d, "d.gguf", "autoencoder_kl");
        CHECK(error_of(d, specs) == "test: two pixart GGUFs in " +
                                        d.string());
        fs::remove_all(d);
    }
    SECTION("a missing part names every required one") {
        const auto d = fresh_dir("miss");
        put(d, "a.gguf", "t5encoder");
        put(d, "b.gguf", "pixart");
        CHECK(error_of(d, specs) ==
              "test: " + d.string() +
                  " needs a t5encoder, a pixart and an autoencoder_kl GGUF"
                  " (hint)");
        fs::remove_all(d);
    }
    SECTION("a missing directory") {
        const auto d = fresh_dir("gone");
        fs::remove_all(d);
        CHECK(error_of(d, specs).rfind("test: cannot list ", 0) == 0);
    }
}

TEST_CASE("find_parts skips a part that runs elsewhere", "[image][parts]") {
    const auto d = fresh_dir("skip");
    put(d, "a.gguf", "qwen2vl");
    put(d, "b.gguf", "qwen2vl");  // two, but skipped: no error
    put(d, "c.gguf", "qwen_image");
    put(d, "d.gguf", "qwen_image_vae");
    const PartSpec specs[] = {
        {.arch = "qwen2vl", .skip = true},
        {.arch = "clip", .label = "clip (mmproj)", .skip = true},
        {.arch = "qwen_image"},
        {.arch = "qwen_image_vae"}};
    const auto p = find_parts(d.string(), specs, "test");
    CHECK(p.slot[0] == nullptr);
    CHECK(p.slot[1] == nullptr);
    CHECK(p.files.size() == 2);
    // The missing-part error leaves the skipped parts out.
    fs::remove(d / "d.gguf");
    CHECK(error_of(d, specs) ==
          "test: " + d.string() +
              " needs a qwen_image and a qwen_image_vae GGUF (hint)");
    // Not skipped: the label stands in for the architecture.
    const PartSpec local[] = {{.arch = "clip", .label = "clip (mmproj)"},
                              {.arch = "qwen_image"}};
    CHECK(error_of(d, local) ==
          "test: " + d.string() +
              " needs a clip (mmproj) and a qwen_image GGUF (hint)");
    fs::remove_all(d);
}
