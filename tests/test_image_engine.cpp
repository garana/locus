#include "locus/server/image_engine.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/variants.hpp"

using locus::server::ImageEngine;
using locus::server::ImageEngineHost;
using locus::server::pick_image_engine;

namespace {

/** A CUDA GEMM that takes the quantized tile types and IQ4_XS, as the
 *  backend's does today (the picker asks it, i#1660). */
bool fake_gemm_takes(locus::gguf::TensorType t) {
    using T = locus::gguf::TensorType;
    return t == T::kQ4_K || t == T::kQ5_K || t == T::kQ6_K ||
           t == T::kQ8_0 || t == T::kIQ4_XS;
}

}  // namespace

// i#1617: with LOCUS_IMAGE_ENGINE unset, unified-memory Vulkan, else the
// CPU; a discrete Vulkan device is not taken, nor a CUDA device while
// the DiT's weight type is unknown (i#1660 covers the known types).
TEST_CASE("the image engine follows the host's devices", "[server]") {
    struct Row {
        bool unified, vulkan, cuda;
        ImageEngine want;
    };
    const Row rows[] = {
        {false, false, false, ImageEngine::kCpu},
        {false, true, false, ImageEngine::kCpu},  // a discrete Vulkan GPU
        {false, false, true, ImageEngine::kCpu},  // a CUDA GPU
        {false, true, true, ImageEngine::kCpu},
        {true, true, false, ImageEngine::kVulkan},
        {true, true, true, ImageEngine::kVulkan},
    };
    for (const Row& r : rows) {
        CAPTURE(r.unified, r.vulkan, r.cuda);
        const auto pick =
            pick_image_engine(ImageEngineHost{r.unified, r.vulkan, r.cuda},
                              nullptr);
        CHECK(pick.engine == r.want);
        CHECK_FALSE(pick.why.empty());
    }
    // A host with a CUDA device is told how to use it.
    const auto cu = pick_image_engine(ImageEngineHost{false, false, true},
                                      nullptr);
    CHECK(cu.why.find("LOCUS_IMAGE_ENGINE=cuda") != std::string::npos);
}

// LOCUS_IMAGE_ENGINE picks any engine the host can run, the CPU always,
// and names itself as the reason.
TEST_CASE("LOCUS_IMAGE_ENGINE picks a usable engine", "[server]") {
    const ImageEngineHost all{true, true, true};
    CHECK(pick_image_engine(all, "cpu").engine == ImageEngine::kCpu);
    CHECK(pick_image_engine(all, "cuda").engine == ImageEngine::kCuda);
    const ImageEngineHost discrete{false, true, false};
    const auto vk = pick_image_engine(discrete, "vulkan");
    CHECK(vk.engine == ImageEngine::kVulkan);
    CHECK(vk.why == "LOCUS_IMAGE_ENGINE=vulkan");
    CHECK(pick_image_engine(ImageEngineHost{}, "cpu").engine ==
          ImageEngine::kCpu);
}

// A name the host cannot run, or no engine at all, fails at start with
// the reason, instead of quietly running elsewhere.
TEST_CASE("LOCUS_IMAGE_ENGINE refuses what the host cannot run",
          "[server]") {
    const ImageEngineHost none{};
    CHECK_THROWS_WITH(pick_image_engine(none, "cuda"),
                      "LOCUS_IMAGE_ENGINE=cuda: no usable cuda device");
    CHECK_THROWS_WITH(pick_image_engine(none, "vulkan"),
                      "LOCUS_IMAGE_ENGINE=vulkan: no usable vulkan device");
    CHECK_THROWS_WITH(pick_image_engine(none, "metal"),
                      "LOCUS_IMAGE_ENGINE=metal: not one of cpu, vulkan, "
                      "cuda");
    CHECK_THROWS_AS(pick_image_engine(none, ""), std::invalid_argument);
}

// i#1661: the VAE stage follows the DiT's pick unless
// LOCUS_IMAGE_VAE_ENGINE names one, which must be usable as the DiT's.
TEST_CASE("LOCUS_IMAGE_VAE_ENGINE picks the VAE stage's engine",
          "[server]") {
    using locus::server::pick_image_vae_engine;
    const ImageEngineHost cuda{false, false, true};
    // Unset: the DiT's engine, whatever it is.
    const auto dit_cpu = pick_image_engine(cuda, nullptr);
    CHECK(pick_image_vae_engine(cuda, dit_cpu, nullptr).engine ==
          ImageEngine::kCpu);
    const auto dit_cuda = pick_image_engine(cuda, "cuda");
    const auto same = pick_image_vae_engine(cuda, dit_cuda, nullptr);
    CHECK(same.engine == ImageEngine::kCuda);
    CHECK(same.why == "as the DiT");
    const ImageEngineHost unified{true, true, false};
    CHECK(pick_image_vae_engine(unified, pick_image_engine(unified, nullptr),
                                nullptr)
              .engine == ImageEngine::kVulkan);
    // Set: the DiT on CUDA, the VAE on the CPU (the small-card split).
    const auto split = pick_image_vae_engine(cuda, dit_cuda, "cpu");
    CHECK(split.engine == ImageEngine::kCpu);
    CHECK(split.why == "LOCUS_IMAGE_VAE_ENGINE=cpu");
    CHECK(pick_image_vae_engine(cuda, dit_cpu, "cuda").engine ==
          ImageEngine::kCuda);
    // What the host cannot run fails, naming the variable.
    CHECK_THROWS_WITH(pick_image_vae_engine(cuda, dit_cpu, "vulkan"),
                      "LOCUS_IMAGE_VAE_ENGINE=vulkan: no usable vulkan "
                      "device");
    CHECK_THROWS_WITH(pick_image_vae_engine(cuda, dit_cpu, "metal"),
                      "LOCUS_IMAGE_VAE_ENGINE=metal: not one of cpu, "
                      "vulkan, cuda");
}

// i#1665: a DiT with a Metal path (FLUX.1, PixArt, Ideogram 4.6) asks
// for Metal only when its own switch is on and LOCUS_IMAGE_ENGINE is
// unset; a forced engine wins, so `cpu` keeps every stage off Metal.
TEST_CASE("a forced LOCUS_IMAGE_ENGINE wins over the Metal DiT picks",
          "[server]") {
    using locus::server::dit_wants_metal;
    CHECK(dit_wants_metal(true, false));
    CHECK_FALSE(dit_wants_metal(false, false));
    CHECK_FALSE(dit_wants_metal(true, true));
    CHECK_FALSE(dit_wants_metal(false, true));
}

// i#1660: on a host with a CUDA device and no unified-memory Vulkan one,
// a DiT whose weights the CUDA GEMM takes runs on CUDA; any other stays
// on the CPU, and the reason says which. The GEMM's types come from the
// host (the backend's own answer); here a fake one.
TEST_CASE("CUDA is the automatic image engine for a quantized DiT",
          "[server]") {
    using locus::gguf::TensorType;
    const ImageEngineHost cuda{false, false, true, &fake_gemm_takes};
    for (const TensorType t : {TensorType::kQ8_0, TensorType::kQ4_K,
                               TensorType::kQ5_K, TensorType::kQ6_K,
                               TensorType::kIQ4_XS}) {
        CAPTURE(static_cast<int>(t));
        const auto pick = pick_image_engine(cuda, nullptr, t);
        CHECK(pick.engine == ImageEngine::kCuda);
        CHECK_FALSE(pick.forced);
    }
    CHECK(pick_image_engine(cuda, nullptr, TensorType::kQ8_0).why ==
          "a CUDA device, whose GEMM takes the DiT's q8_0 weights");
    // F32: no CUDA GEMM (i#1642).
    const auto f32 = pick_image_engine(cuda, nullptr, TensorType::kF32);
    CHECK(f32.engine == ImageEngine::kCpu);
    CHECK(f32.why.find("f32") != std::string::npos);
    CHECK(f32.why.find("LOCUS_IMAGE_ENGINE=cuda") != std::string::npos);
    // BF16 and F16 move when the GEMM takes them (i#1869), whatever the
    // DiT's size: the pool copies what it cannot hold. The fake GEMM
    // above does not take them, so they stay on the CPU there.
    for (const auto t : {TensorType::kBF16, TensorType::kF16}) {
        CAPTURE(static_cast<int>(t));
        CHECK(pick_image_engine(cuda, nullptr, t).engine ==
              ImageEngine::kCpu);
    }
    // A type the GEMM adds (Q4_0, BF16, F16 in a GEMM that takes all)
    // moves to CUDA with no change here; F32 stays on the CPU even then,
    // and a forced LOCUS_IMAGE_ENGINE=cuda still moves it.
    const ImageEngineHost all{false, false, true,
                              [](TensorType) { return true; }};
    for (const auto t :
         {TensorType::kQ4_0, TensorType::kBF16, TensorType::kF16}) {
        CAPTURE(static_cast<int>(t));
        CHECK(pick_image_engine(all, nullptr, t).engine ==
              ImageEngine::kCuda);
    }
    CHECK(pick_image_engine(all, nullptr, TensorType::kBF16).why ==
          "a CUDA device, whose GEMM takes the DiT's bf16 weights");
    const auto all_f32 = pick_image_engine(all, nullptr, TensorType::kF32);
    CHECK(all_f32.engine == ImageEngine::kCpu);
    CHECK(all_f32.why.find("f32") != std::string::npos);
    CHECK(pick_image_engine(all, "cuda", TensorType::kF32).engine ==
          ImageEngine::kCuda);
    // No answer from the backend: the CPU.
    CHECK(pick_image_engine(ImageEngineHost{false, false, true}, nullptr,
                            TensorType::kQ8_0)
              .engine == ImageEngine::kCpu);
    // A type with no GEMM dequant (Q4_0) stays on the CPU.
    CHECK(pick_image_engine(cuda, nullptr, TensorType::kQ4_0).engine ==
          ImageEngine::kCpu);
    // Unified Vulkan first; no CUDA device, the CPU; forced wins.
    CHECK(pick_image_engine(ImageEngineHost{true, true, true}, nullptr,
                            TensorType::kQ8_0)
              .engine == ImageEngine::kVulkan);
    CHECK(pick_image_engine(ImageEngineHost{}, nullptr, TensorType::kQ8_0)
              .engine == ImageEngine::kCpu);
    const auto cpu = pick_image_engine(cuda, "cpu", TensorType::kQ8_0);
    CHECK(cpu.engine == ImageEngine::kCpu);
    CHECK(cpu.forced);
}

// The backend's answer the server passes to the picker: the GEMM types
// on a CUDA build, none on any other.
TEST_CASE("backend cuda_gemm_takes names the CUDA GEMM's types",
          "[server]") {
    using locus::gguf::TensorType;
    using locus::backend::cuda_gemm_takes;
    if (!locus::backend::cuda_backend_usable()) {
        CHECK_FALSE(cuda_gemm_takes(TensorType::kQ8_0));
        return;
    }
    CHECK(cuda_gemm_takes(TensorType::kQ8_0));
    CHECK(cuda_gemm_takes(TensorType::kQ4_K));
    CHECK(cuda_gemm_takes(TensorType::kIQ4_XS));
    CHECK(cuda_gemm_takes(TensorType::kBF16));  // i#1642
    CHECK_FALSE(cuda_gemm_takes(TensorType::kF32));
    CHECK_FALSE(cuda_gemm_takes(TensorType::kQ4_0));
}

// i#1660 with i#1661: a DiT on CUDA by the automatic rule takes the VAE
// stage with it (on a GT 1030 the VAE ran 2 to 3x faster on CUDA than on
// the CPU); LOCUS_IMAGE_VAE_ENGINE still moves it.
TEST_CASE("an automatic CUDA DiT takes the VAE with it", "[server]") {
    using locus::gguf::TensorType;
    using locus::server::pick_image_vae_engine;
    const ImageEngineHost cuda{false, false, true, &fake_gemm_takes};
    const auto dit = pick_image_engine(cuda, nullptr, TensorType::kQ8_0);
    REQUIRE(dit.engine == ImageEngine::kCuda);
    const auto vae = pick_image_vae_engine(cuda, dit, nullptr);
    CHECK(vae.engine == ImageEngine::kCuda);
    CHECK(vae.why == "as the DiT");
    CHECK(pick_image_vae_engine(cuda, dit, "cpu").engine ==
          ImageEngine::kCpu);
    const auto forced = pick_image_engine(cuda, "cuda", TensorType::kQ8_0);
    CHECK(pick_image_vae_engine(cuda, forced, nullptr).engine ==
          ImageEngine::kCuda);
}

// The DiT's weight type: the type with the most bytes among matrices, so
// F32 norms and biases do not hide a quantized DiT.
TEST_CASE("main_weight_type reads a DiT's matrices", "[server]") {
    using locus::gguf::TensorInfo;
    using locus::gguf::TensorType;
    using locus::server::main_weight_type;
    const auto t = [](TensorType type, std::uint32_t dims,
                      std::uint64_t bytes) {
        TensorInfo i;
        i.n_dims = dims;
        i.type = type;
        i.nbytes = bytes;
        return i;
    };
    const std::vector<TensorInfo> q8 = {
        t(TensorType::kF32, 1, 1000000),  // a norm: not a matrix
        t(TensorType::kF32, 2, 400), t(TensorType::kQ8_0, 2, 1000),
        t(TensorType::kQ8_0, 2, 1000)};
    CHECK(main_weight_type(q8) == TensorType::kQ8_0);
    const std::vector<TensorInfo> f32 = {t(TensorType::kF32, 2, 5000),
                                         t(TensorType::kQ8_0, 2, 1000)};
    CHECK(main_weight_type(f32) == TensorType::kF32);
    CHECK_FALSE(main_weight_type(std::vector<TensorInfo>{
                    t(TensorType::kF32, 1, 64)})
                    .has_value());
    CHECK(locus::server::is_dit_arch("qwen_image_21"));
    CHECK(locus::server::is_dit_arch("flux"));
    CHECK_FALSE(locus::server::is_dit_arch("autoencoder_kl"));
    CHECK_FALSE(locus::server::is_dit_arch("qwen3vl"));
}
