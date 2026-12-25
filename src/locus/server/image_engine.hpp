#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "locus/gguf/gguf.hpp"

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
    /** An operator's variable named it (not the automatic rule). */
    bool forced = false;
};

/**
 * Whether the CUDA GEMM's 16-bit weights (BF16, F16) are in: PR#1834
 * (i#1642) adds them. TODO(PR#1834): set true when it lands, so a BF16
 * or F16 DiT takes CUDA automatically too. F32 has no CUDA GEMM.
 */
inline constexpr bool kCudaGemm16Bit = false;

/**
 * Whether the CUDA prefill GEMM takes a weight type: the types
 * has_gemm_dequant takes in cuda_matvec.cu (Q4_K, Q5_K, Q6_K, Q8_0,
 * IQ4_XS), and BF16 and F16 with `sixteen_bit`. Without the GEMM a DiT's
 * linears run the batch kernel, slower than the CPU on a small card
 * (PixArt F32 on a GTX 750 Ti: 6071 s against 1204 s).
 *
 * @param t The DiT's main weight type (main_weight_type).
 * @param sixteen_bit Whether BF16 and F16 count (kCudaGemm16Bit).
 */
inline bool cuda_gemm_takes(gguf::TensorType t,
                            bool sixteen_bit = kCudaGemm16Bit) {
    using T = gguf::TensorType;
    switch (t) {
        case T::kQ4_K:
        case T::kQ5_K:
        case T::kQ6_K:
        case T::kQ8_0:
        case T::kIQ4_XS:
            return true;
        case T::kBF16:
        case T::kF16:
            return sixteen_bit;
        default:
            return false;
    }
}

/** @returns Whether a GGUF's general.architecture is a diffusion DiT's:
 *  flux, flux2, ideogram46, pixart, qwen_image, qwen_image_21. */
inline bool is_dit_arch(std::string_view arch) {
    return arch == "flux" || arch == "flux2" || arch == "ideogram46" ||
           arch == "pixart" || arch == "qwen_image" ||
           arch == "qwen_image_21";
}

/**
 * The weight type that holds the most bytes among a GGUF's matrices (two
 * or more dims), so a quantized DiT with F32 norms reads as quantized.
 *
 * @returns The type, or nullopt when there is no matrix.
 */
inline std::optional<gguf::TensorType> main_weight_type(
    std::span<const gguf::TensorInfo> tensors) {
    std::map<gguf::TensorType, std::uint64_t> bytes;
    for (const auto& t : tensors) {
        if (t.n_dims >= 2) bytes[t.type] += t.nbytes;
    }
    std::optional<gguf::TensorType> best;
    std::uint64_t most = 0;
    for (const auto& [type, n] : bytes) {
        if (n > most) {
            most = n;
            best = type;
        }
    }
    return best;
}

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
    return {*e, why, true};
}

/**
 * The diffusion models' DiT engine: the one `forced` names when set
 * (the operator's LOCUS_IMAGE_ENGINE); else Vulkan when its device
 * imports host memory; else CUDA when a CUDA device is usable and its
 * GEMM takes the DiT's weights (i#1660: on a GT 1030 the Qwen-Image 2.1
 * q8_0 DiT ran 4.6x faster there); else the CPU. A discrete Vulkan
 * device is taken only when forced.
 *
 * @param host What the host has.
 * @param forced LOCUS_IMAGE_ENGINE's value, or null when unset.
 * @param dit_type The loaded DiT's main weight type, or nullopt when
 *     unknown (no DiT GGUF found).
 * @returns The engine and the reason.
 * @throws std::invalid_argument when forced is not a known engine, or
 *     names one the host cannot run.
 */
inline ImageEnginePick pick_image_engine(
    const ImageEngineHost& host, const char* forced,
    std::optional<gguf::TensorType> dit_type = std::nullopt) {
    if (forced != nullptr) {
        return forced_image_engine(host, "LOCUS_IMAGE_ENGINE", forced);
    }
    if (host.unified_vulkan) {
        return {ImageEngine::kVulkan, "a unified-memory Vulkan device"};
    }
    if (host.cuda_usable) {
        if (!dit_type) {
            return {ImageEngine::kCpu,
                    "the CPU: the DiT's weight type is unknown; "
                    "LOCUS_IMAGE_ENGINE=cuda uses the CUDA device"};
        }
        const std::string type(gguf::tensor_type_name(*dit_type));
        if (cuda_gemm_takes(*dit_type)) {
            return {ImageEngine::kCuda,
                    "a CUDA device, whose GEMM takes the DiT's " + type +
                        " weights"};
        }
        return {ImageEngine::kCpu,
                "the CPU: the CUDA GEMM does not take the DiT's " + type +
                    " weights (i#1642); LOCUS_IMAGE_ENGINE=cuda uses the "
                    "CUDA device"};
    }
    return {ImageEngine::kCpu, "no unified-memory Vulkan device"};
}

/**
 * The VAE stage's engine (i#1661): the VAE, and the text encoders and
 * vision towers that take ops (CLIP and T5 for FLUX.1 and PixArt, the
 * edits' vision towers). The one `forced` names when set (the
 * operator's LOCUS_IMAGE_VAE_ENGINE); else the CPU when the DiT took
 * CUDA by the automatic rule (i#1660); else the DiT's pick. On a GT 1030
 * the Qwen-Image 2.1 DiT ran 4.6x faster on CUDA, while the VAE ran 13x
 * slower there than on the CPU: `cuda` for the DiT and `cpu` for the
 * VAE takes the best of both. A forced LOCUS_IMAGE_ENGINE=cuda keeps the
 * VAE with the DiT, as before.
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
    if (dit.engine == ImageEngine::kCuda && !dit.forced) {
        return {ImageEngine::kCpu,
                "the CPU, as the DiT took CUDA by default (a 2 GB card ran "
                "the VAE 13x slower than the CPU, i#1661); "
                "LOCUS_IMAGE_VAE_ENGINE=cuda moves it"};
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
