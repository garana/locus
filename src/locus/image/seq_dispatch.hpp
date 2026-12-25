#pragma once

#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>

#include "locus/backend/cuda_seq.hpp"
#include "locus/backend/metal/seq.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/vulkan_seq.hpp"
#include "locus/sys/env.hpp"

namespace locus::image {

/**
 * @param env A model's GPU switch (LOCUS_FLUX_GPU, ...), or nullptr
 *     for a model that has none.
 * @returns false when that variable is set to an off value (0, false,
 *     off, no, empty; sys::env_flag).
 */
inline bool gpu_switch_on(const char* env) {
    return env == nullptr || sys::env_flag(env, true);
}

/**
 * with_gpu_seq over any three Seq types, so a test can pass fakes.
 * Each needs a static available().
 */
template <class Vk, class Mt, class Cu, class F>
auto with_seq(const backend::Ops& op, const char* env, F&& f)
    -> std::optional<decltype(f.template operator()<Vk>())> {
    const auto run = [&]<class Seq>()
        -> std::optional<decltype(f.template operator()<Vk>())> {
        if (Seq::available() && gpu_switch_on(env)) {
            return f.template operator()<Seq>();
        }
        return std::nullopt;
    };
    switch (op.seq) {
        case backend::SeqKind::kVulkan:
            return run.template operator()<Vk>();
        case backend::SeqKind::kMetal:
            return run.template operator()<Mt>();
        case backend::SeqKind::kCuda:
            return run.template operator()<Cu>();
        case backend::SeqKind::kNone:
            break;
    }
    return std::nullopt;
}

/**
 * Runs an image model's whole step on the GPU that `op` names
 * (Ops::seq), when that GPU is present and the model's switch is not
 * "0". A Seq is the object that runs a whole step on one device.
 *
 * @param op The image ops the server picked.
 * @param env The model's GPU switch, or nullptr.
 * @param f A lambda `[&]<class Seq>() { ... }`, called with the Seq.
 * @returns f's result, or nullopt when the step stays on the per-op
 *     path (CPU ops, no device, or the switch set to "0").
 */
template <class F>
auto with_gpu_seq(const backend::Ops& op, const char* env, F&& f) {
    return with_seq<backend::VulkanSeq, backend::metal::Seq,
                    backend::CudaSeq>(op, env, std::forward<F>(f));
}

}  // namespace locus::image
