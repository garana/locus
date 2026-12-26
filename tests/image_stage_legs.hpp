#pragma once

#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"

/**
 * The split engines a pipeline test runs (i#1661): the DiT on one ops
 * object and the VAE stage (the VAE, and a text encoder or vision tower
 * that takes ops) on another, as the server does with
 * LOCUS_IMAGE_VAE_ENGINE set.
 */
namespace image_stage_legs {

/** One split run. */
struct Leg {
    const char* name;
    const locus::backend::Ops* dit;
    const locus::backend::Ops* vae;
    /** Whether a GPU runs a stage: its error is reported, not bounded
     *  by the CPU's tolerance (each test's GPU bound is still to be
     *  measured). */
    bool gpu;
};

/**
 * @returns The DiT on the best CPU backend with the VAE stage on the
 *     scalar one (two ops objects, so a pipeline that mixes them up
 *     still runs both), then the DiT on CUDA with the VAE stage on the
 *     CPU when a CUDA device is usable (i#1661's small-card split).
 */
inline std::vector<Leg> legs() {
    const auto& cpu = locus::backend::best_backend().ops;
    const locus::backend::Backend* scalar =
        locus::backend::find_backend("scalar");
    const locus::backend::Ops* other =
        scalar != nullptr && scalar->available ? &scalar->ops : &cpu;
    std::vector<Leg> v = {{"cpu dit, scalar vae", &cpu, other, false}};
    if (locus::backend::cuda_backend_usable()) {
        v.push_back({"cuda dit, cpu vae", &locus::backend::cuda_image_ops(),
                     &cpu, true});
    }
    return v;
}

/**
 * Whether an exception's message is a backend's out-of-device-memory
 * failure: CudaSeq's "device allocation failed" or Vulkan's "vulkan:
 * allocate memory".
 *
 * @param what The exception's message.
 * @returns true for a device allocation failure.
 */
inline bool is_device_oom(std::string_view what) {
    return what.find("device allocation failed") != std::string_view::npos ||
           what.find("vulkan: allocate memory") != std::string_view::npos;
}

/**
 * Runs one leg. A GPU leg that runs out of device memory (a small card,
 * when an earlier leg still holds the device) is skipped with a WARN;
 * any other exception, and every CPU leg's, fails the test as usual.
 *
 * @param leg The leg.
 * @param run Makes the leg's output.
 * @returns The output, or nullopt for a skipped GPU leg.
 */
template <class F>
auto try_run(const Leg& leg, F&& run) -> std::optional<decltype(run())> {
    try {
        return run();
    } catch (const std::runtime_error& e) {
        if (!leg.gpu || !is_device_oom(e.what())) {
            throw;
        }
        WARN(leg.name << ": skipped, out of device memory: " << e.what());
        return std::nullopt;
    }
}

}  // namespace image_stage_legs
