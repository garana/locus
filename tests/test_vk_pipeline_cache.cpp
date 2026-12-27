#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/backend/vulkan/context.hpp"
#include "locus/backend/vulkan/pipeline_cache.hpp"

namespace fs = std::filesystem;
using namespace locus::backend::vk;

namespace {

/** Sets one variable for a scope, and puts the old value back after. */
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            old_ = old;
        }
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (old_) {
            ::setenv(name_, old_->c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    std::optional<std::string> old_;
};

/** A fresh folder under the temp folder, removed at the end. */
struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rd;
        path = fs::temp_directory_path() /
               ("locus-vkpc-" + std::to_string(::getpid()) + "-" +
                std::to_string(rd()));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

PipelineCacheKey test_key() {
    PipelineCacheKey k;
    k.vendor = 0x106b;
    k.device = 0x1a2b3c4d;
    k.driver = 7;
    for (std::size_t i = 0; i < k.uuid.size(); ++i) {
        k.uuid[i] = static_cast<std::uint8_t>(0xa0 + i);
    }
    return k;
}

/** A VkPipelineCacheHeaderVersionOne for `k`, then `extra` bytes. */
std::vector<std::uint8_t> header_for(const PipelineCacheKey& k,
                                     std::size_t extra) {
    std::vector<std::uint8_t> d(32 + extra, 0x5a);
    auto put = [&](std::size_t at, std::uint32_t v) {
        for (int b = 0; b < 4; ++b) {
            d[at + b] = static_cast<std::uint8_t>(v >> (8 * b));
        }
    };
    put(0, 32);
    put(4, 1);
    put(8, k.vendor);
    put(12, k.device);
    std::copy(k.uuid.begin(), k.uuid.end(), d.begin() + 16);
    return d;
}

std::vector<fs::path> cache_files(const fs::path& dir) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        out.push_back(e.path());
    }
    return out;
}

/**
 * Keeps a test run out of the user's cache folder: with
 * LOCUS_VK_PIPELINE_CACHE unset, the run's contexts (and the child
 * processes tests start) share a temp folder, removed at the end.
 */
class PipelineCacheListener : public Catch::EventListenerBase {
public:
    using Catch::EventListenerBase::EventListenerBase;

    void testRunStarting(const Catch::TestRunInfo&) override {
        if (std::getenv("LOCUS_VK_PIPELINE_CACHE") != nullptr) {
            return;
        }
        std::random_device rd;
        dir_ = fs::temp_directory_path() /
               ("locus-test-vkpc-" + std::to_string(::getpid()) + "-" +
                std::to_string(rd()));
        ::setenv("LOCUS_VK_PIPELINE_CACHE", dir_.c_str(), 1);
    }

    void testRunEnded(const Catch::TestRunStats&) override {
        if (dir_.empty()) {
            return;
        }
        std::error_code ec;
        fs::remove_all(dir_, ec);
        ::unsetenv("LOCUS_VK_PIPELINE_CACHE");
    }

private:
    fs::path dir_;
};

}  // namespace

CATCH_REGISTER_LISTENER(PipelineCacheListener)

TEST_CASE("vk pipeline cache: the folder follows the environment",
          "[vk_pcache]") {
    std::string why;
    {
        ScopedEnv a("LOCUS_VK_PIPELINE_CACHE", "/tmp/x");
        CHECK(pipeline_cache_dir(why) == fs::path("/tmp/x"));
    }
    for (const char* off : {"", "0", "off", "FALSE", "no"}) {
        CAPTURE(off);
        ScopedEnv a("LOCUS_VK_PIPELINE_CACHE", off);
        why.clear();
        CHECK_FALSE(pipeline_cache_dir(why).has_value());
        CHECK_FALSE(why.empty());
    }
    ScopedEnv a("LOCUS_VK_PIPELINE_CACHE", nullptr);
    {
        ScopedEnv x("XDG_CACHE_HOME", "/c");
        CHECK(pipeline_cache_dir(why) == fs::path("/c/locus"));
    }
    {
        // A relative XDG_CACHE_HOME is ignored, as the spec says.
        ScopedEnv x("XDG_CACHE_HOME", "rel");
        ScopedEnv h("HOME", "/h");
#if defined(__APPLE__)
        CHECK(pipeline_cache_dir(why) == fs::path("/h/Library/Caches/locus"));
#else
        CHECK(pipeline_cache_dir(why) == fs::path("/h/.cache/locus"));
#endif
    }
    {
        ScopedEnv x("XDG_CACHE_HOME", nullptr);
        ScopedEnv h("HOME", nullptr);
        why.clear();
        CHECK_FALSE(pipeline_cache_dir(why).has_value());
        CHECK(why == "no HOME and no XDG_CACHE_HOME");
    }
}

TEST_CASE("vk pipeline cache: one file per device and driver",
          "[vk_pcache]") {
    const PipelineCacheKey k = test_key();
    CHECK(pipeline_cache_file_name(k) ==
          "vk-pipelines-0000106b-1a2b3c4d-00000007-"
          "a0a1a2a3a4a5a6a7a8a9aaabacadaeaf.bin");
    PipelineCacheKey d = k;
    d.driver = 8;
    CHECK(pipeline_cache_file_name(d) != pipeline_cache_file_name(k));
}

TEST_CASE("vk pipeline cache: the header must match the device",
          "[vk_pcache]") {
    const PipelineCacheKey k = test_key();
    const std::vector<std::uint8_t> good = header_for(k, 100);
    CHECK(pipeline_cache_header_ok(good, k));
    CHECK(pipeline_cache_header_ok(header_for(k, 0), k));
    CHECK_FALSE(pipeline_cache_header_ok(
        std::span(good).first(16), k));  // cut short
    auto bad = good;
    bad[16 + 15] ^= 1;  // one UUID byte
    CHECK_FALSE(pipeline_cache_header_ok(bad, k));
    bad = good;
    bad[8] ^= 1;  // vendor
    CHECK_FALSE(pipeline_cache_header_ok(bad, k));
    bad = good;
    bad[12] ^= 1;  // device
    CHECK_FALSE(pipeline_cache_header_ok(bad, k));
    bad = good;
    bad[4] = 2;  // header version
    CHECK_FALSE(pipeline_cache_header_ok(bad, k));
    bad = good;
    bad[0] = 16;  // header size under 32
    CHECK_FALSE(pipeline_cache_header_ok(bad, k));
    bad = good;
    bad[1] = 1;  // header size past the data
    CHECK_FALSE(pipeline_cache_header_ok(bad, k));
}

TEST_CASE("vk pipeline cache: write and read a whole private file",
          "[vk_pcache]") {
    TempDir t;
    const fs::path dir = t.path / "a" / "locus";
    const std::vector<std::uint8_t> data = header_for(test_key(), 1000);
    std::string err;
    REQUIRE(write_pipeline_cache(dir, "f.bin", data, err));
    struct stat st {};
    REQUIRE(::stat(dir.c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == 0700);
    REQUIRE(::stat((dir / "f.bin").c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == 0600);
    CHECK(read_pipeline_cache(dir / "f.bin") == data);
    // No temp file is left behind.
    CHECK(cache_files(dir) == std::vector<fs::path>{dir / "f.bin"});
    // A second write replaces it whole.
    const std::vector<std::uint8_t> two = header_for(test_key(), 10);
    REQUIRE(write_pipeline_cache(dir, "f.bin", two, err));
    CHECK(read_pipeline_cache(dir / "f.bin") == two);
    // Missing, too short, or a symlink: nothing.
    CHECK(read_pipeline_cache(dir / "none.bin").empty());
    {
        std::ofstream(dir / "short.bin") << "0123456789";
    }
    CHECK(read_pipeline_cache(dir / "short.bin").empty());
    fs::create_symlink(dir / "f.bin", dir / "link.bin");
    CHECK(read_pipeline_cache(dir / "link.bin").empty());
}

TEST_CASE("vk pipeline cache: refuses a folder others can write",
          "[vk_pcache]") {
    TempDir t;
    fs::create_directories(t.path);
    fs::permissions(t.path,
                    fs::perms::owner_all | fs::perms::group_all |
                        fs::perms::others_all,
                    fs::perm_options::replace);
    std::string err;
    const std::vector<std::uint8_t> data = header_for(test_key(), 0);
    CHECK_FALSE(write_pipeline_cache(t.path, "f.bin", data, err));
    CHECK_FALSE(err.empty());
    CHECK_FALSE(fs::exists(t.path / "f.bin"));
    // A symlink to a folder is refused too (lstat).
    TempDir u;
    fs::create_directories(u.path);
    fs::permissions(u.path, fs::perms::owner_all, fs::perm_options::replace);
    const fs::path link = u.path.string() + "-link";
    fs::create_directory_symlink(u.path, link);
    CHECK_FALSE(write_pipeline_cache(link, "f.bin", data, err));
    fs::remove(link);
}

TEST_CASE("vk pipeline cache: a context saves and then loads its pipelines",
          "[vulkan][vk_pcache]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    TempDir t;
    ScopedEnv e("LOCUS_VK_PIPELINE_CACHE", t.path.c_str());
    {
        VulkanContext cold;
        CHECK_FALSE(cold.pipeline_cache_loaded());
        CHECK(cold.pipeline_cache_saved());
    }
    const std::vector<fs::path> files = cache_files(t.path);
    REQUIRE(files.size() == 1);
    CHECK(files[0].filename().string().starts_with("vk-pipelines-"));
    {
        VulkanContext warm;
        CHECK(warm.pipeline_cache_loaded());
        CHECK_FALSE(warm.pipeline_cache_saved());  // nothing new
    }
    // One UUID byte changed: ignored, and written again. A driver may
    // save only the 32-byte header (llvmpipe does); the UUID is in it.
    std::vector<std::uint8_t> d = read_pipeline_cache(files[0]);
    REQUIRE(d.size() >= 32);
    d[16] ^= 0xff;
    {
        std::ofstream(files[0], std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(d.data()),
                   static_cast<std::streamsize>(d.size()));
    }
    {
        VulkanContext other;
        CHECK_FALSE(other.pipeline_cache_loaded());
        CHECK(other.pipeline_cache_saved());
    }
    // Cut to 16 bytes: ignored, and written again.
    fs::resize_file(files[0], 16);
    {
        VulkanContext cut;
        CHECK_FALSE(cut.pipeline_cache_loaded());
        CHECK(cut.pipeline_cache_saved());
    }
}

// Bench (i#1704): one context start in this process, in ms. Run it in
// fresh processes with LOCUS_VK_PIPELINE_CACHE=0, then an empty folder
// twice (cold, warm), to see what the cache saves.
TEST_CASE("vk pipeline cache: time one context start",
          "[.][bench][vulkan][vk_pcache]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    const auto t0 = std::chrono::steady_clock::now();
    VulkanContext ctx;
    const auto t1 = std::chrono::steady_clock::now();
    std::printf(
        "vk context start: %.1f ms (cache loaded %d, saved %d)\n",
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        ctx.pipeline_cache_loaded() ? 1 : 0,
        ctx.pipeline_cache_saved() ? 1 : 0);
    SUCCEED();
}

TEST_CASE("vk pipeline cache: off writes nothing", "[vulkan][vk_pcache]") {
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device / kernels not built");
    }
    ScopedEnv e("LOCUS_VK_PIPELINE_CACHE", "0");
    VulkanContext ctx;
    CHECK_FALSE(ctx.pipeline_cache_loaded());
    CHECK_FALSE(ctx.pipeline_cache_saved());
}
