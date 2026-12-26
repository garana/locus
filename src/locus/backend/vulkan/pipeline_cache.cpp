#include "locus/backend/vulkan/pipeline_cache.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <system_error>

#include "locus/sys/env.hpp"

namespace locus::backend::vk {

namespace fs = std::filesystem;

namespace {

/** The size of VkPipelineCacheHeaderVersionOne. */
constexpr std::size_t kHeaderBytes = 32;

/** @returns The little-endian 32-bit value at `p`. */
std::uint32_t le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           static_cast<std::uint32_t>(p[1]) << 8 |
           static_cast<std::uint32_t>(p[2]) << 16 |
           static_cast<std::uint32_t>(p[3]) << 24;
}

/** @returns Whether `v` is one of the off forms ("", 0, false, off,
 *  no; any case), as sys::env_flag reads them. */
bool off_value(std::string_view v) {
    std::string low(v);
    for (char& c : low) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return low.empty() || low == "0" || low == "false" || low == "off" ||
           low == "no";
}

/** @returns `v` from the environment when set and not empty. */
std::optional<std::string> nonempty_env(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return std::nullopt;
    }
    return std::string(v);
}

}  // namespace

std::optional<fs::path> pipeline_cache_dir(std::string& why_off) {
    if (const auto v = sys::env_str("LOCUS_VK_PIPELINE_CACHE")) {
        if (off_value(*v)) {
            why_off = "LOCUS_VK_PIPELINE_CACHE turns it off";
            return std::nullopt;
        }
        return fs::path(*v);
    }
    if (const auto xdg = nonempty_env("XDG_CACHE_HOME");
        xdg && fs::path(*xdg).is_absolute()) {
        return fs::path(*xdg) / "locus";
    }
    if (const auto home = nonempty_env("HOME")) {
#if defined(__APPLE__)
        return fs::path(*home) / "Library" / "Caches" / "locus";
#else
        return fs::path(*home) / ".cache" / "locus";
#endif
    }
    why_off = "no HOME and no XDG_CACHE_HOME";
    return std::nullopt;
}

std::string pipeline_cache_file_name(const PipelineCacheKey& key) {
    char ids[64];
    std::snprintf(ids, sizeof(ids), "%08x-%08x-%08x-", key.vendor,
                  key.device, key.driver);
    std::string name = std::string("vk-pipelines-") + ids;
    static constexpr char kHex[] = "0123456789abcdef";
    for (const std::uint8_t b : key.uuid) {
        name += kHex[b >> 4];
        name += kHex[b & 15];
    }
    return name + ".bin";
}

bool pipeline_cache_header_ok(std::span<const std::uint8_t> data,
                              const PipelineCacheKey& key) {
    if (data.size() < kHeaderBytes) {
        return false;
    }
    const std::uint32_t header_size = le32(data.data());
    // VK_PIPELINE_CACHE_HEADER_VERSION_ONE.
    return header_size >= kHeaderBytes && header_size <= data.size() &&
           le32(data.data() + 4) == 1 && le32(data.data() + 8) == key.vendor &&
           le32(data.data() + 12) == key.device &&
           std::memcmp(data.data() + 16, key.uuid.data(), 16) == 0;
}

std::vector<std::uint8_t> read_pipeline_cache(const fs::path& file) {
    const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return {};
    }
    std::vector<std::uint8_t> out;
    struct stat st {};
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
        st.st_uid == ::geteuid() &&
        st.st_size >= static_cast<off_t>(kHeaderBytes) &&
        st.st_size <= static_cast<off_t>(kPipelineCacheMaxBytes)) {
        out.resize(static_cast<std::size_t>(st.st_size));
        std::size_t got = 0;
        while (got < out.size()) {
            const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                break;
            }
            got += static_cast<std::size_t>(n);
        }
        if (got != out.size()) {
            out.clear();  // shrank under us: start empty
        }
    }
    ::close(fd);
    return out;
}

bool write_pipeline_cache(const fs::path& dir, const std::string& name,
                          std::span<const std::uint8_t> data,
                          std::string& error) {
    std::error_code ec;
    if (fs::create_directories(dir, ec)) {
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace,
                        ec);
    }
    struct stat st {};
    if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        error = dir.string() + ": not a directory";
        return false;
    }
    if (st.st_uid != ::geteuid() || (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        error = dir.string() +
                ": owned by another user, or group or others can write it";
        return false;
    }
    std::random_device rd;
    char suffix[48];
    std::snprintf(suffix, sizeof(suffix), ".%ld.%08x.tmp",
                  static_cast<long>(::getpid()),
                  static_cast<unsigned>(rd()));
    const fs::path tmp = dir / (name + suffix);
    const fs::path dst = dir / name;
    const int fd = ::open(tmp.c_str(),
                          O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                          0600);
    if (fd < 0) {
        error = tmp.string() + ": " + std::strerror(errno);
        return false;
    }
    std::size_t put = 0;
    while (put < data.size()) {
        const ssize_t n = ::write(fd, data.data() + put, data.size() - put);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        put += static_cast<std::size_t>(n);
    }
    const bool closed = ::close(fd) == 0;
    if (put != data.size() || !closed ||
        ::rename(tmp.c_str(), dst.c_str()) != 0) {
        error = dst.string() + ": " + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

}  // namespace locus::backend::vk
