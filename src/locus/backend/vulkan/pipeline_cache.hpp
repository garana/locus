#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace locus::backend::vk {

/**
 * The on-disk Vulkan pipeline cache (i#1704): the file logic, apart from
 * the Vulkan calls so tests reach it without a device. The context
 * builds a VkPipelineCache from the file at init, passes it to every
 * pipeline it creates, and writes the cache's data back after.
 */

/** What names one device and driver's pipeline cache. */
struct PipelineCacheKey {
    std::uint32_t vendor = 0;  ///< VkPhysicalDeviceProperties::vendorID
    std::uint32_t device = 0;  ///< ::deviceID
    std::uint32_t driver = 0;  ///< ::driverVersion
    std::array<std::uint8_t, 16> uuid{};  ///< ::pipelineCacheUUID
};

/** A file past this is ignored, so the cache cannot grow without end. */
inline constexpr std::size_t kPipelineCacheMaxBytes = 64u << 20;

/**
 * The folder of the cache files: LOCUS_VK_PIPELINE_CACHE when set ("",
 * "0", "false", "off" or "no" turn the cache off), else
 * $XDG_CACHE_HOME/locus (an absolute path only), else
 * $HOME/Library/Caches/locus on macOS and $HOME/.cache/locus elsewhere.
 * @param why_off Receives why the cache is off, when it is.
 * @returns The folder, or nullopt when the cache is off (also with no
 *     HOME and no XDG_CACHE_HOME).
 */
std::optional<std::filesystem::path> pipeline_cache_dir(std::string& why_off);

/**
 * @returns "vk-pipelines-<vendor>-<device>-<driver>-<uuid>.bin", the
 *     ids in hex: two GPUs or drivers never share a file.
 */
std::string pipeline_cache_file_name(const PipelineCacheKey& key);

/**
 * Whether `data` starts with a VkPipelineCacheHeaderVersionOne for this
 * device: header size at least 32, version one, the same vendor,
 * device and pipelineCacheUUID (all little-endian, as the spec writes
 * them). Some drivers crash on another device's data, so a mismatch is
 * never passed to Vulkan.
 */
bool pipeline_cache_header_ok(std::span<const std::uint8_t> data,
                              const PipelineCacheKey& key);

/**
 * Reads a cache file. Opens with O_NOFOLLOW and reads only a regular
 * file this user owns, of 32 bytes up to kPipelineCacheMaxBytes.
 * @returns Its bytes, or empty when it is missing or fails a check.
 */
std::vector<std::uint8_t> read_pipeline_cache(
    const std::filesystem::path& file);

/**
 * Writes a cache file whole: makes `dir` (mode 0700) when missing,
 * refuses a `dir` that is not a directory this user owns or that
 * group or others can write, writes a temp file of its own name (pid
 * and a random number, O_CREAT|O_EXCL|O_NOFOLLOW, mode 0600) and renames
 * it over `dir`/`name`. Two writers (two processes, or two contexts of
 * one) each rename a whole file; the last one wins, and a reader never
 * sees half a file.
 * @param error Receives why it failed.
 * @returns Whether the file was written.
 */
bool write_pipeline_cache(const std::filesystem::path& dir,
                          const std::string& name,
                          std::span<const std::uint8_t> data,
                          std::string& error);

}  // namespace locus::backend::vk
