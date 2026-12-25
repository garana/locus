#include "locus/server/image_engine.hpp"

#include <stdexcept>
#include <string>

#include "catch_amalgamated.hpp"

using locus::server::ImageEngine;
using locus::server::ImageEngineHost;
using locus::server::pick_image_engine;

// i#1617: with LOCUS_IMAGE_ENGINE unset, unified-memory Vulkan, else the
// CPU; a discrete Vulkan device or a CUDA device is not taken (a whole
// image ran slower on the 2 GB cards' CUDA than on the CPU, i#1659).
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
