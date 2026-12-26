#pragma once

#include <cstddef>
#include <optional>

#include "locus/sys/env.hpp"

namespace locus::backend {

/**
 * Reads LOCUS_GPU_POOL_MB, the weight pool's byte budget in MiB, for the
 * CUDA and the Vulkan pool alike (sys::env_u64, as main reads it since
 * PR#1805).
 * @returns The budget in bytes (the MiB value shifted left by 20): 0
 *     when the value is 0 or not a number, the caller's default then;
 *     std::nullopt when the variable is not set.
 */
inline std::optional<std::size_t> gpu_pool_mb_env() {
    if (!sys::env_str("LOCUS_GPU_POOL_MB")) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(sys::env_u64("LOCUS_GPU_POOL_MB", 0))
           << 20;
}

}  // namespace locus::backend
