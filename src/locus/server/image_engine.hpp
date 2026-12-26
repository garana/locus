#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

/**
 * The image models' engine choice (i#1617), apart from the GPU probes, so
 * a test covers every case on a host with no GPU. The server feeds it
 * what the host has and LOCUS_IMAGE_ENGINE, and runs the models' linears
 * on the engine it returns.
 */
namespace locus::server {

/** Where the diffusion models run their linears. */
enum class ImageEngine : std::uint8_t { kCpu, kVulkan, kCuda };

/** @returns "cpu", "vulkan" or "cuda". */
inline std::string_view image_engine_name(ImageEngine e) {
    switch (e) {
        case ImageEngine::kVulkan: return "vulkan";
        case ImageEngine::kCuda: return "cuda";
        case ImageEngine::kCpu: break;
    }
    return "cpu";
}

/** @returns The engine a name ("cpu", "vulkan", "cuda") names, or
 *  nullopt for any other text. */
inline std::optional<ImageEngine> parse_image_engine(std::string_view s) {
    if (s == "cpu") return ImageEngine::kCpu;
    if (s == "vulkan") return ImageEngine::kVulkan;
    if (s == "cuda") return ImageEngine::kCuda;
    return std::nullopt;
}

/** What the host offers the image models. */
struct ImageEngineHost {
    /** A Vulkan device that imports host memory (unified memory): the
     *  mapped weights cost it nothing. */
    bool unified_vulkan = false;
    /** A usable Vulkan device of any kind. */
    bool vulkan_usable = false;
    /** A usable CUDA device. */
    bool cuda_usable = false;
};

/** An engine and why it was picked, for the startup engine line. */
struct ImageEnginePick {
    ImageEngine engine = ImageEngine::kCpu;
    std::string why;
};

/**
 * The engine an operator's variable names.
 *
 * @param var The variable's name, for the reason and the error.
 * @param value Its value (not null).
 * @returns The engine, with "<var>=<value>" as the reason.
 * @throws std::invalid_argument when value is not a known engine, or
 *     names one the host cannot run.
 */
inline ImageEnginePick forced_image_engine(const ImageEngineHost& host,
                                           std::string_view var,
                                           const char* value) {
    const std::string why = std::string(var) + "=" + value;
    const auto e = parse_image_engine(value);
    if (!e) {
        throw std::invalid_argument(why + ": not one of cpu, vulkan, cuda");
    }
    const bool ok = *e == ImageEngine::kCpu ||
                    (*e == ImageEngine::kVulkan && host.vulkan_usable) ||
                    (*e == ImageEngine::kCuda && host.cuda_usable);
    if (!ok) {
        throw std::invalid_argument(why + ": no usable " +
                                    std::string(image_engine_name(*e)) +
                                    " device");
    }
    return {*e, why};
}

/**
 * The diffusion models' engine: the one `forced` names when set (the
 * operator's LOCUS_IMAGE_ENGINE); else Vulkan when its device imports
 * host memory; else the CPU. A discrete Vulkan device and a CUDA device
 * are taken only when forced: on the 2 GB cards a whole image ran slower
 * on CUDA than on the CPU (the VAE's convs fall back to one thread on a
 * full card, i#1659; F32 weights take no GEMM, i#1642), though its DiT
 * steps ran 4.6x faster (Qwen-Image 2.1 on a GT 1030).
 *
 * @param host What the host has.
 * @param forced LOCUS_IMAGE_ENGINE's value, or null when unset.
 * @returns The engine and the reason.
 * @throws std::invalid_argument when forced is not a known engine, or
 *     names one the host cannot run.
 */
inline ImageEnginePick pick_image_engine(const ImageEngineHost& host,
                                         const char* forced) {
    if (forced != nullptr) {
        return forced_image_engine(host, "LOCUS_IMAGE_ENGINE", forced);
    }
    if (host.unified_vulkan) {
        return {ImageEngine::kVulkan, "a unified-memory Vulkan device"};
    }
    if (host.cuda_usable) {
        return {ImageEngine::kCpu,
                "the CPU by default; LOCUS_IMAGE_ENGINE=cuda uses the CUDA "
                "device (its VAE convs fall back to one thread on a full "
                "card, i#1659)"};
    }
    return {ImageEngine::kCpu, "no unified-memory Vulkan device"};
}

/**
 * The VAE stage's engine (i#1661): the VAE, and the text encoders and
 * vision towers that take ops (CLIP and T5 for FLUX.1 and PixArt, the
 * edits' vision towers). The one `forced` names when set (the
 * operator's LOCUS_IMAGE_VAE_ENGINE); else the DiT's pick, so nothing
 * changes unless it is set. On a GT 1030 the Qwen-Image 2.1 DiT ran
 * 4.6x faster on CUDA, while the VAE ran 13x slower there than on the
 * CPU: `cuda` for the DiT and `cpu` for the VAE takes the best of both.
 *
 * @param host What the host has.
 * @param dit pick_image_engine's result.
 * @param forced LOCUS_IMAGE_VAE_ENGINE's value, or null when unset.
 * @returns The engine and the reason.
 * @throws std::invalid_argument as forced_image_engine.
 */
inline ImageEnginePick pick_image_vae_engine(const ImageEngineHost& host,
                                             const ImageEnginePick& dit,
                                             const char* forced) {
    if (forced != nullptr) {
        return forced_image_engine(host, "LOCUS_IMAGE_VAE_ENGINE", forced);
    }
    return {dit.engine, "as the DiT"};
}

/**
 * Whether a DiT with a Metal path (FLUX.1, PixArt, Ideogram 4.6) asks
 * for Metal before the shared pick (i#1665): only when the model's own
 * switch is on and LOCUS_IMAGE_ENGINE is unset. A forced engine wins,
 * so `cpu` puts every stage on the CPU. The caller still checks that a
 * Metal device is usable.
 *
 * @param model_on LOCUS_FLUX_METAL, LOCUS_PIXART_METAL or
 *     LOCUS_IDEOGRAM_METAL read as a flag (on when unset).
 * @param forced Whether LOCUS_IMAGE_ENGINE is set.
 * @returns true when the DiT should run on Metal if it can.
 */
inline bool dit_wants_metal(bool model_on, bool forced) {
    return model_on && !forced;
}

}  // namespace locus::server
