#pragma once

#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>

#include "locus/sys/env.hpp"

namespace locus::backend {

/** How gpu_pool_mb_env reads the number. Each pool keeps the parse it
 *  had; the two differ only for a value of 2^63 MiB or more. */
enum class PoolMbParse {
    kUnsigned,  ///< std::strtoull (the CUDA pool)
    kSigned,    ///< std::atoll (the Vulkan pool)
};

/**
 * Reads LOCUS_GPU_POOL_MB, the weight pool's byte budget in MiB.
 * @param how The parse the calling pool uses.
 * @returns The budget in bytes (the MiB value shifted left by 20): 0
 *     when the value is 0 or not a number, the caller's default then;
 *     std::nullopt when the variable is not set.
 */
inline std::optional<std::size_t> gpu_pool_mb_env(PoolMbParse how) {
    // Through the sys/env helper (no raw getenv), but parsed here: each
    // pool keeps its own parse.
    const std::optional<std::string> mb = sys::env_str("LOCUS_GPU_POOL_MB");
    if (!mb) {
        return std::nullopt;
    }
    if (how == PoolMbParse::kSigned) {
        return static_cast<std::size_t>(std::atoll(mb->c_str())) << 20;
    }
    return static_cast<std::size_t>(std::strtoull(mb->c_str(), nullptr, 10))
           << 20;
}

}  // namespace locus::backend
