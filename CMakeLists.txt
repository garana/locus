cmake_minimum_required(VERSION 3.24)
project(locus VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Warning flags are C++-only: nvcc does not understand -Wpedantic on
# CUDA sources (host-side warnings go through -Xcompiler instead).
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# GCC 12's libstdc++ trips its own -Wrestrict and -Wstringop-overflow at
# -O3 (std::string operator+, vector copies): 22 false positives in a
# full build (i#1000). Off for GCC 12 only; other compilers keep them.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-Wno-restrict;-Wno-stringop-overflow>")
endif()
# No implicit fused multiply-add (i#458): GCC and clang fuse a * b + c
# by default wherever the target has FMA (always on arm64, never on
# x86-64 without -mfma), so plain C++ would round differently per host.
# Explicit FMA intrinsics in the SIMD kernels are not affected.
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")

# Profiling (i#1381): frame pointers in every function, so a sampling
# profiler (Linux perf, an eBPF profiler) walks the stack cheaply;
# LOCUS_FRAME_POINTERS=OFF drops them. LOCUS_DEBUG_INFO=ON adds -g at
# the same optimization level (the same code, file and line in the
# profile), for profiling hosts.
option(LOCUS_FRAME_POINTERS "Keep frame pointers for profilers" ON)
option(LOCUS_DEBUG_INFO "Add debug info (-g) to the build" OFF)
if(LOCUS_FRAME_POINTERS)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-mno-omit-leaf-frame-pointer
                            LOCUS_HAS_LEAF_FRAME_POINTER)
    if(LOCUS_HAS_LEAF_FRAME_POINTER)
        add_compile_options(
            "$<$<COMPILE_LANGUAGE:CXX>:-mno-omit-leaf-frame-pointer>")
    endif()
endif()
if(LOCUS_DEBUG_INFO)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-g>")
endif()

add_library(locus
    src/locus/backend/cpu_ops.cpp
    src/locus/backend/matvec_avx2.cpp
    src/locus/backend/matvec_neon.cpp
    src/locus/backend/matvec_sse4.cpp
    src/locus/backend/matvec_vulkan.cpp
    src/locus/backend/accelerate.cpp
    src/locus/backend/cuda_stub.cpp
    src/locus/backend/fallbacks.cpp
    src/locus/backend/gpu_metrics.cpp
    src/locus/backend/gpu_profile.cpp
    src/locus/backend/metal/attention.cpp
    src/locus/backend/metal/conv.cpp
    src/locus/backend/metal/kv_pool.cpp
    src/locus/backend/metal/matvec.cpp
    src/locus/backend/metal/seq.cpp
    src/locus/backend/registry.cpp
    src/locus/backend/repack.cpp
    src/locus/backend/vulkan/context.cpp
    src/locus/backend/vulkan/pipeline_cache.cpp
    src/locus/chat/template.cpp
    src/locus/chat/harmony.cpp
    src/locus/config/config_file.cpp
    src/locus/engine/disk_prefix_key.cpp
    src/locus/engine/disk_prefix_store.cpp
    src/locus/engine/disk_prefix_worker.cpp
    src/locus/engine/engine.cpp
    src/locus/engine/helper_prefix_store.cpp
    src/locus/engine/metrics.cpp
    src/locus/engine/prefix_cache.cpp
    src/locus/auth/token_cache.cpp
    src/locus/auth/auth_client.cpp
    src/locus/gguf/gguf.cpp
    src/locus/kv/block_allocator.cpp
    src/locus/kv/paged_cache.cpp
    src/locus/kv/kv_quant.cpp
    src/locus/sys/features.cpp
    src/locus/sys/meminfo.cpp
    src/locus/model/arch.cpp
    src/locus/model/codec.cpp
    src/locus/model/deepseek41.cpp
    src/locus/audio/snac.cpp
    src/locus/image/vq16.cpp
    src/locus/image/janus.cpp
    src/locus/image/janus_vision.cpp
    src/locus/image/janus_vision_vulkan.cpp
    src/locus/image/hidream.cpp
    src/locus/image/hidream_sampler.cpp
    src/locus/image/qwen_vae.cpp
    src/locus/image/qwen_image_21_dit.cpp
    src/locus/image/qwen_image_21_text.cpp
    src/locus/image/qwen_image_21_text_encoder.cpp
    src/locus/image/qwen_image_21_pipeline.cpp
    src/locus/image/qwen_image_dit.cpp
    src/locus/image/qwen_image_dit_vulkan.cpp
    src/locus/image/qwen_image_sampler.cpp
    src/locus/image/qwen_edit_pipeline.cpp
    src/locus/image/qwen_image_pipeline.cpp
    src/locus/image/qwen_image_text_encoder.cpp
    src/locus/image/qwen_vision.cpp
    src/locus/image/qwen3_vision.cpp
    src/locus/image/qwen_edit_text.cpp
    src/locus/image/qwen_vl_chat.cpp
    src/locus/image/qwen_edit_image.cpp
    src/locus/image/classifier.cpp
    src/locus/image/cnn.cpp
    src/locus/image/inception.cpp
    src/locus/image/resnet.cpp
    src/locus/image/pixart_dit.cpp
    src/locus/image/pixart_sampler.cpp
    src/locus/image/dense.cpp
    src/locus/image/part_dir.cpp
    src/locus/image/lora.cpp
    src/locus/image/sd_vae.cpp
    src/locus/image/pixart_pipeline.cpp
    src/locus/image/pixart_dit_vulkan.cpp
    src/locus/image/t5_encoder.cpp
    src/locus/image/clip_text.cpp
    src/locus/image/flux_dit.cpp
    src/locus/image/flux2_dit.cpp
    src/locus/image/flux2_dit_vulkan.cpp
    src/locus/image/ideogram46_dit.cpp
    src/locus/image/ideogram46_dit_vulkan.cpp
    src/locus/image/snapback.cpp
    src/locus/image/ideogram46_sampler.cpp
    src/locus/image/ideogram46_text.cpp
    src/locus/image/ideogram46_text_encoder.cpp
    src/locus/image/ideogram46_pipeline.cpp
    src/locus/image/flux2_text.cpp
    src/locus/image/flux2_text_encoder.cpp
    src/locus/image/t5_text_encoder.cpp
    src/locus/image/flux2_pipeline.cpp
    src/locus/image/flux_dit_vulkan.cpp
    src/locus/image/flux_sampler.cpp
    src/locus/image/flux_pipeline.cpp
    src/locus/image/ltxv_dit.cpp
    src/locus/image/ltxv_vae.cpp
    src/locus/image/ltxv_pipeline.cpp
    src/locus/video/ffmpeg.cpp
    src/locus/video/jobs.cpp
    src/locus/image/janus_chat.cpp
    src/locus/image/png.cpp
    src/locus/image/inflate.cpp
    src/locus/image/png_decode.cpp
    src/locus/image/jpeg_decode.cpp
    src/locus/image/image_input.cpp
    src/locus/audio/wav.cpp
    src/locus/model/gbnf.cpp
    src/locus/model/grammar_constraint.cpp
    src/locus/model/json_schema_gbnf.cpp
    src/locus/model/stream_guard.cpp
    src/locus/model/transformer.cpp
    src/locus/model/transformer_cuda.cpp
    src/locus/model/transformer_metal.cpp
    src/locus/model/transformer_vulkan.cpp
    src/locus/model/transformer_vulkan_batch.cpp
    src/locus/model/transformer_vulkan_multi.cpp
    src/locus/model/expert_cache.cpp
    src/locus/metrics/expert_metrics.cpp
    src/locus/metrics/moe_stats.cpp
    src/locus/metrics/stage_metrics.cpp
    src/locus/model/sampling.cpp
    src/locus/model/speculative.cpp
    src/locus/pipeline/driver.cpp
    src/locus/pipeline/expert_client.cpp
    src/locus/pipeline/expert_server.cpp
    src/locus/pipeline/handshake.cpp
    src/locus/pipeline/handshake_gate.cpp
    src/locus/pipeline/message.cpp
    src/locus/pipeline/mdns.cpp
    src/locus/pipeline/resolver.cpp
    src/locus/router/router.cpp
    src/locus/pipeline/stage.cpp
    src/locus/pipeline/stage_executor.cpp
    src/locus/pipeline/stage_server.cpp
    src/locus/pipeline/text_encoder_client.cpp
    src/locus/pipeline/text_encoder_server.cpp
    src/locus/server/engine_group.cpp
    src/locus/server/engine_loop.cpp
    src/locus/server/errors.cpp
    src/locus/server/gen_reply.cpp
    src/locus/server/server.cpp
    src/locus/server/route_helpers.cpp
    src/locus/server/routes_audio.cpp
    src/locus/server/routes_chat.cpp
    src/locus/server/routes_embed.cpp
    src/locus/server/routes_images.cpp
    src/locus/server/routes_metrics.cpp
    src/locus/server/responses.cpp
    src/locus/server/tools.cpp
    src/locus/server/image_lora.cpp
    src/locus/server/model_headers.cpp
    src/locus/server/image_routes.cpp
    src/locus/server/guard.cpp
    src/locus/server/classifier_guard.cpp
    src/locus/http/base64.cpp
    src/locus/http/client.cpp
    src/locus/http/http.cpp
    src/locus/http/loop_connection.cpp
    src/locus/http/loop_server.cpp
    src/locus/http/server.cpp
    src/locus/http/metrics.cpp
    src/locus/http/metrics_text.cpp
    src/locus/sys/child_fds.cpp
    src/locus/sys/env.cpp
    src/locus/sys/f16.cpp
    src/locus/sys/helper_connection.cpp
    src/locus/sys/helper_message.cpp
    src/locus/sys/helper_spawn.cpp
    src/locus/sys/mmap_file.cpp
    src/locus/sys/net.cpp
    src/locus/sys/poller.cpp
    src/locus/sys/pprof.cpp
    src/locus/sys/sha256.cpp
    src/locus/sys/thread_name.cpp
    src/locus/sys/thread_pool.cpp
    src/locus/sys/perf_counters.cpp
    src/locus/sys/histogram.cpp
    src/locus/tok/bpe_tokenizer.cpp
    src/locus/tok/clip_tokenizer.cpp
    src/locus/tok/eog.cpp
    src/locus/tok/tokenizer.cpp
    src/locus/tok/ugm_tokenizer.cpp
    src/locus/tok/unicode.cpp
    src/locus/tok/unicode_flags.cpp
    src/locus/tok/wpm_tokenizer.cpp
    src/locus/embed/bert.cpp
    src/locus/embed/deberta.cpp
    src/locus/embed/embedding_model.cpp
    third_party/llama/unicode-data.cpp
)
target_include_directories(locus SYSTEM PRIVATE
    third_party/ggml
    third_party/json
    third_party/llama
)
find_package(Threads REQUIRED)
target_link_libraries(locus PUBLIC Threads::Threads)
# res_nquery / ns_parserr for the resolver's record TTL (i#40).
target_link_libraries(locus PUBLIC resolv)

# Layering (i#1696): the backend (kernels, device contexts) includes no
# model/, kv/ or tok/ header; the model calls the backend, not the
# reverse. Checked at configure time over every file under
# src/locus/backend (cuda/ and metal/ too).
file(GLOB_RECURSE LOCUS_BACKEND_FILES CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/src/locus/backend/*)
set(LOCUS_LAYER_ERRORS "")
foreach(src IN LISTS LOCUS_BACKEND_FILES)
    file(STRINGS ${src} hits
         REGEX "^[ \t]*#[ \t]*include[ \t]*[<\"]locus/(model|kv|tok)/")
    foreach(hit IN LISTS hits)
        file(RELATIVE_PATH rel ${CMAKE_SOURCE_DIR} ${src})
        string(APPEND LOCUS_LAYER_ERRORS "\n  ${rel}: ${hit}")
    endforeach()
endforeach()
if(LOCUS_LAYER_ERRORS)
    message(FATAL_ERROR
        "src/locus/backend must not include model/, kv/ or tok/ "
        "headers:${LOCUS_LAYER_ERRORS}")
endif()

add_executable(locus-run tools/run_main.cpp)
target_link_libraries(locus-run PRIVATE locus)

add_executable(locus-server tools/server_main.cpp)
target_link_libraries(locus-server PRIVATE locus)
# server.hpp includes json.hpp (the image handlers take the parsed body).
target_include_directories(locus-server SYSTEM PRIVATE third_party/json)

add_executable(locus-gguf tools/gguf_info_main.cpp)
target_link_libraries(locus-gguf PRIVATE locus)

add_executable(locus-stream-guard tools/stream_guard_main.cpp)
target_link_libraries(locus-stream-guard PRIVATE locus)

add_executable(locus-embed tools/embed_main.cpp)
target_link_libraries(locus-embed PRIVATE locus)
target_include_directories(locus-embed SYSTEM PRIVATE third_party/json)

add_executable(locus-auth-helper tools/auth_helper_main.cpp)
target_link_libraries(locus-auth-helper PRIVATE locus)

add_executable(locus-prefix-helper tools/prefix_helper_main.cpp)
target_link_libraries(locus-prefix-helper PRIVATE locus)
add_executable(locus-prefix-clean tools/prefix_clean_main.cpp)
target_link_libraries(locus-prefix-clean PRIVATE locus)

add_executable(locus-stage tools/stage_main.cpp)
target_link_libraries(locus-stage PRIVATE locus)

add_executable(locus-driver tools/driver_main.cpp)
target_link_libraries(locus-driver PRIVATE locus)

add_executable(locus-experts tools/experts_main.cpp)
target_link_libraries(locus-experts PRIVATE locus)

add_executable(locus-text-encoder tools/text_encoder_main.cpp)
target_link_libraries(locus-text-encoder PRIVATE locus)

add_executable(locus-router tools/router_main.cpp)
target_link_libraries(locus-router PRIVATE locus)
target_include_directories(locus PUBLIC src)

# The Metal backend (i#865): Objective-C++ in its own files on Apple, a
# stub elsewhere. Metal and Foundation are system frameworks; the
# kernels are compiled at run time from kernels.metal, which CMake
# embeds as a string (reconfiguring when the file changes).
if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
    enable_language(OBJCXX)
    target_sources(locus PRIVATE src/locus/backend/metal/context.mm)
    set_source_files_properties(src/locus/backend/metal/context.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-Wall;-Wextra;-Wpedantic")
    target_link_libraries(locus PRIVATE "-framework Metal"
                                        "-framework Foundation")
    # Accelerate's cblas_sgemm for the CPU's batched prefill under
    # LOCUS_CPU_FAST (i#782); a system framework like Metal.
    target_link_libraries(locus PRIVATE "-framework Accelerate")
    target_compile_definitions(locus PRIVATE LOCUS_HAS_ACCELERATE)
    set(LOCUS_METAL_KERNELS_FILE
        ${CMAKE_SOURCE_DIR}/src/locus/backend/metal/kernels.metal)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 ${LOCUS_METAL_KERNELS_FILE})
    file(READ ${LOCUS_METAL_KERNELS_FILE} LOCUS_METAL_KERNELS)
    set(LOCUS_METAL_GEN ${CMAKE_BINARY_DIR}/generated/locus/backend/metal)
    # Pieces of 32000 bytes: one literal over 65536 is past what
    # -Woverlength-strings allows; context.mm joins them.
    set(LOCUS_METAL_SRC "#pragma once\n// kernels.metal, embedded by CMake.\n")
    string(APPEND LOCUS_METAL_SRC "constexpr const char* kKernelParts[] = {\n")
    string(LENGTH "${LOCUS_METAL_KERNELS}" LOCUS_METAL_LEN)
    set(LOCUS_METAL_AT 0)
    while(LOCUS_METAL_AT LESS LOCUS_METAL_LEN)
        string(SUBSTRING "${LOCUS_METAL_KERNELS}" ${LOCUS_METAL_AT} 32000
               LOCUS_METAL_PIECE)
        string(APPEND LOCUS_METAL_SRC
               "    R\"MSL(${LOCUS_METAL_PIECE})MSL\",\n")
        math(EXPR LOCUS_METAL_AT "${LOCUS_METAL_AT} + 32000")
    endwhile()
    string(APPEND LOCUS_METAL_SRC "};\n")
    # Written as is, and copied over only when it changed.
    file(WRITE ${LOCUS_METAL_GEN}/kernels_src.hpp.new "${LOCUS_METAL_SRC}")
    configure_file(${LOCUS_METAL_GEN}/kernels_src.hpp.new
                   ${LOCUS_METAL_GEN}/kernels_src.hpp COPYONLY)
    target_include_directories(locus PRIVATE ${CMAKE_BINARY_DIR}/generated)
else()
    target_sources(locus PRIVATE src/locus/backend/metal/context_stub.cpp)
endif()

# ----------------------------------------------------------------
# Vectorized CPU support: probe which SIMD flags the compiler
# accepts; each kernel variant is its own source file built with
# only its flags, and locus::sys::detect() picks the best variant
# at runtime.
# ----------------------------------------------------------------
include(CheckCXXCompilerFlag)

option(LOCUS_NEON_DOTPROD_VARIANT
       "Build the NEON dot-product variant even when the default target has dotprod"
       OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    # NEON is baseline on arm64. The 8-bit dot product (sdot) is not:
    # when the default target lacks it (GCC on the Pi 5), build the
    # NEON kernels again with it, picked at runtime on asimddp.
    set(LOCUS_SIMD_VARIANTS "neon")
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
        #if !defined(__ARM_FEATURE_DOTPROD)
        #error no dotprod
        #endif
        int main() { return 0; }" LOCUS_CC_DEFAULT_DOTPROD)
    # The variant keeps the baseline flags and gives only its own
    # functions the dot-product target (a pragma, see the file); the
    # check compiles a vdotq_s32 call in a function with that target.
    check_cxx_source_compiles("
        #include <arm_neon.h>
        __attribute__((target(\"arch=armv8.2-a+dotprod\")))
        int32x4_t f(int32x4_t a, int8x16_t b, int8x16_t c) {
            return vdotq_s32(a, b, c);
        }
        int main() { return 0; }" LOCUS_CC_DOTPROD_TARGET)
    if(LOCUS_CC_DOTPROD_TARGET AND
       (NOT LOCUS_CC_DEFAULT_DOTPROD OR LOCUS_NEON_DOTPROD_VARIANT))
        list(APPEND LOCUS_SIMD_VARIANTS "neon_dotprod")
        target_sources(locus PRIVATE
            src/locus/backend/matvec_neon_dotprod.cpp)
        target_compile_definitions(locus PUBLIC
            LOCUS_HAS_NEON_DOTPROD_VARIANT=1)
    endif()
    # sdot by lane on four interleaved rows: the block-32 and K-quant
    # batch kernels over the load-time copies, on any CPU with dotprod.
    # (smmla on i8mm CPUs measured slower than this on the M2 Pro and
    # the M4 Max, i#1317, so there is no i8mm variant.)
    check_cxx_source_compiles("
        #include <arm_neon.h>
        __attribute__((target(\"arch=armv8.2-a+dotprod\")))
        int32x4_t f(int32x4_t a, int8x16_t b, int8x16_t c) {
            return vdotq_laneq_s32(a, b, c, 1);
        }
        int main() { return 0; }" LOCUS_CC_DOTPROD_LANE_TARGET)
    if(LOCUS_CC_DOTPROD_LANE_TARGET)
        list(APPEND LOCUS_SIMD_VARIANTS "neon_dotprod_fast")
        target_sources(locus PRIVATE
            src/locus/backend/matvec_neon_dotprod_fast.cpp)
        target_compile_definitions(locus PUBLIC
            LOCUS_HAS_NEON_DOTPROD_FAST_VARIANT=1)
    endif()
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    # The sse4 file gives only its own functions the SSE4.1 target (a
    # pragma opened after its headers), so the standard-library code it
    # instantiates stays baseline. The registry and the avx2 kernels
    # call the sse4 ones, so an x86-64 build needs this variant.
    check_cxx_compiler_flag("-msse4.1" LOCUS_CC_SSE41)
    if(NOT LOCUS_CC_SSE41)
        message(FATAL_ERROR "locus on x86-64 needs a compiler with SSE4.1")
    endif()
    set(LOCUS_SIMD_VARIANTS "sse4")
    target_compile_definitions(locus PUBLIC LOCUS_HAS_SSE4_VARIANT=1)
    # The SSE4 kernels again with AVX (no AVX2) for Sandy / Ivy Bridge:
    # the file gives only the kernels the SSE4.1 + AVX target (a pragma,
    # see the file), picked at runtime when the CPU has AVX.
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
        #include <immintrin.h>
        __attribute__((target(\"avx\")))
        __m256 f(__m256 a, __m256 b) { return _mm256_add_ps(a, b); }
        int main() { return 0; }" LOCUS_CC_AVX_TARGET)
    if(LOCUS_CC_AVX_TARGET)
        list(APPEND LOCUS_SIMD_VARIANTS "sse4_avx")
        target_sources(locus PRIVATE src/locus/backend/matvec_sse4_avx.cpp)
        target_compile_definitions(locus PUBLIC
            LOCUS_HAS_SSE4_AVX_VARIANT=1)
    endif()
    # The avx2 file gives only its own functions the AVX2 + FMA target (a
    # pragma opened after its headers, as the sse4 files do), so
    # the standard-library code it instantiates stays baseline.
    check_cxx_compiler_flag("-mavx2" LOCUS_CC_AVX2)
    if(LOCUS_CC_AVX2)
        list(APPEND LOCUS_SIMD_VARIANTS "avx2")
    endif()
    check_cxx_compiler_flag("-mavx512f" LOCUS_CC_AVX512)
    if(LOCUS_CC_AVX512)
        list(APPEND LOCUS_SIMD_VARIANTS "avx512")
    endif()
endif()
message(STATUS "locus SIMD variants: ${LOCUS_SIMD_VARIANTS}")

# ----------------------------------------------------------------
# Vulkan (optional): find the loader and a shader compiler; each
# compute shader is compiled to SPIR-V and embedded as a uint32_t
# array header (glslangValidator --vn, or glslc -mfmt=c wrapped by
# cmake/wrap_spv.cmake).
# ----------------------------------------------------------------
find_package(Vulkan QUIET)
if(Vulkan_FOUND)
    target_compile_definitions(locus PRIVATE LOCUS_HAS_VULKAN=1)
    target_link_libraries(locus PRIVATE Vulkan::Vulkan)
    message(STATUS "locus Vulkan: found (${Vulkan_LIBRARY})")

    find_program(GLSLC glslc)
    find_program(GLSLANG_VALIDATOR glslangValidator)
    if(GLSLANG_VALIDATOR OR GLSLC)
        set(LOCUS_SHADERS
            matvec matvec_f16 matvec_q8_0 matvec_q4_0 matvec_q5_0
            matvec_t matvec_q4_k matvec_q5_k matvec_q6_k matvec_q2_k
            matvec_iq2_xxs matvec_iq3_xxs matvec_iq4_xs
            matvec_iq2_s
            rmsnorm rope silu_mul
            conv1d conv1d_transpose snake1d conv2d conv2d_gemm
            attn_paged_q kv_store_q moe_route
            kv_scatter moe_group moe_combine attn_softmax sum_splits
            matvec_t_q8 attn_decode attn_combine attn_decode_grp matvec_q8_0_n
            copy qk_norm_rope bias_rows
            ln_mod head_norm_rope head_split gated_add flash_attn
            # Variants: <kernel>=<source>:<define>[,<define>...], the
            # source compiled again with -D<define> for each.
            matvec_b=matvec:BATCHED
            matvec_f16_b=matvec_f16:BATCHED
            matvec_q8_0_b=matvec_q8_0:BATCHED
            matvec_q8_0_glu=matvec_q8_0:SWIGLU
            matvec_q8_0_glu_b=matvec_q8_0:BATCHED,SWIGLU
            matvec_q8_0_seg=matvec_q8_0:SEGMENTS
            matvec_q8_0_sh_b=matvec_q8_0:BATCHED,SHARED
            matvec_q8_0_glu_sh_b=matvec_q8_0:BATCHED,SWIGLU,SHARED
            matvec_q8_0_p=matvec_q8_0:BATCHED,PAIRS
            matvec_f32_n=matvec_q8_0_n:TYPE_F32
            matvec_q8_0_n_glu=matvec_q8_0_n:SWIGLU
            matvec_q8_0_n1=matvec_q8_0_n:NT1
            matvec_q8_0_n1_glu=matvec_q8_0_n:SWIGLU,NT1
            matvec_q8_0_n2=matvec_q8_0_n:NT2
            matvec_q8_0_n2_glu=matvec_q8_0_n:SWIGLU,NT2
            matvec_q8_0_n4=matvec_q8_0_n:NT4
            matvec_q8_0_n4_glu=matvec_q8_0_n:SWIGLU,NT4
            matvec_q8_0_n_ng=matvec_q8_0_n:NOGUARD
            matvec_q8_0_n_glu_ng=matvec_q8_0_n:SWIGLU,NOGUARD
            matvec_q8_0_glu_p=matvec_q8_0:BATCHED,SWIGLU,PAIRS
            matmul_q8_0=matmul:TYPE_Q8
            matmul_f32=matmul:TYPE_F32
            matmul_q8_0_id=matmul:TYPE_Q8,MOE_ID
            matmul_paged_f32=matmul:TYPE_F32,PAGED
            matmul_paged_t_f32=matmul:TYPE_F32,PAGED_T
            # BK16: smaller shared stage (12800 B vs 25088 B) for
            # devices whose maxComputeSharedMemorySize cannot fit the
            # default tile; create_pipe picks per the device limit.
            matmul_q8_0_small=matmul:TYPE_Q8,BK16
            matmul_f32_small=matmul:TYPE_F32,BK16
            matmul_f16=matmul:TYPE_F16
            matmul_f16_small=matmul:TYPE_F16,BK16
            matmul_bf16=matmul:TYPE_BF16
            matmul_bf16_small=matmul:TYPE_BF16,BK16
            # SMALL: half the query block, 12 KiB of shared memory.
            flash_attn_small=flash_attn:SMALL
            gelu_tanh=gated_add:GELU_TANH
            gelu_erf=gated_add:GELU_ERF
            swiglu=gated_add:SWIGLU
            layer_norm=ln_mod:AFFINE
            rms_mod=ln_mod:AFFINE,RMS
            head_norm_rope_half=head_norm_rope:HALF
            matmul_q8_0_id_small=matmul:TYPE_Q8,MOE_ID,BK16
            matmul_paged_f32_small=matmul:TYPE_F32,PAGED,BK16
            matmul_paged_t_f32_small=matmul:TYPE_F32,PAGED_T,BK16
            matmul_q8_0_h=matmul:TYPE_Q8,F16_STAGE
            matmul_f32_h=matmul:TYPE_F32,F16_STAGE
            matmul_q8_0_id_h=matmul:TYPE_Q8,MOE_ID,F16_STAGE
            matmul_paged_f32_h=matmul:TYPE_F32,PAGED,F16_STAGE
            matmul_paged_t_f32_h=matmul:TYPE_F32,PAGED_T,F16_STAGE
            matmul_paged_f16=matmul:TYPE_F32,PAGED,KV_F16
            matmul_paged_t_f16=matmul:TYPE_F32,PAGED_T,KV_F16
            matmul_paged_f16_small=matmul:TYPE_F32,PAGED,KV_F16,BK16
            matmul_paged_t_f16_small=matmul:TYPE_F32,PAGED_T,KV_F16,BK16
            attn_decode_f16=attn_decode:KV_F16
            attn_decode_grp_f16=attn_decode_grp:KV_F16
            attn_decode_grp8=attn_decode_grp:HG8
            attn_decode_grp8_f16=attn_decode_grp:HG8,KV_F16
            attn_combine_part=attn_combine:PARTIAL
            kv_scatter_f16=kv_scatter:KV_F16
            kv_store_q_b=kv_store_q:BATCHED
            rmsnorm_b=rmsnorm:BATCHED
            rmsnorm_res=rmsnorm:RESID
            rmsnorm_res_b=rmsnorm:BATCHED,RESID
            matmul_f32_id=matmul:TYPE_F32,MOE_ID
            matmul_f32_id_small=matmul:TYPE_F32,MOE_ID,BK16
            rope_b=rope:BATCHED
            rope_neox=rope:NEOX
            rope_neox_b=rope:BATCHED,NEOX
            matvec_q4_k_b=matvec_q4_k:BATCHED
            matvec_q6_k_b=matvec_q6_k:BATCHED
            matvec_q5_0_b=matvec_q5_0:BATCHED
            matvec_q4_0_b=matvec_q5_0:BATCHED,TYPE_Q4_0
            matvec_q3_k=matvec_q4_k:TYPE_Q3K
            matvec_q3_k_b=matvec_q4_k:TYPE_Q3K,BATCHED
            matvec_q3_k_glu=matvec_q4_k:TYPE_Q3K,SWIGLU
            matvec_q3_k_seg=matvec_q4_k:TYPE_Q3K,SEGMENTS
            matvec_iq2_s_b=matvec_iq2_s:BATCHED
            matvec_iq2_xxs_b=matvec_iq2_xxs:BATCHED
            matvec_q4_k_glu_b=matvec_q4_k:BATCHED,SWIGLU
            matvec_q4_k_p=matvec_q4_k:BATCHED,PAIRS
            matvec_q4_k_glu_p=matvec_q4_k:BATCHED,SWIGLU,PAIRS
            matvec_q6_k_p=matvec_q6_k:BATCHED,PAIRS
            matvec_q4_k_seg=matvec_q4_k:SEGMENTS
            matvec_q4_k_glu=matvec_q4_k:SWIGLU
            matmul_q4_k=matmul:TYPE_Q4K
            matmul_q6_k=matmul:TYPE_Q6K
            matmul_q4_k_id=matmul:TYPE_Q4K,MOE_ID
            matmul_q6_k_id=matmul:TYPE_Q6K,MOE_ID
            matmul_q4_k_small=matmul:TYPE_Q4K,BK16
            matmul_q6_k_small=matmul:TYPE_Q6K,BK16
            matmul_q4_k_id_small=matmul:TYPE_Q4K,MOE_ID,BK16
            matmul_q6_k_id_small=matmul:TYPE_Q6K,MOE_ID,BK16
            matmul_q5_0=matmul:TYPE_Q5_0
            matmul_q5_0_id=matmul:TYPE_Q5_0,MOE_ID
            matmul_q5_0_small=matmul:TYPE_Q5_0,BK16
            matmul_q5_0_id_small=matmul:TYPE_Q5_0,MOE_ID,BK16
            matmul_q4_0=matmul:TYPE_Q4_0
            matmul_q4_0_small=matmul:TYPE_Q4_0,BK16
            matmul_q3_k=matmul:TYPE_Q3K
            matmul_q3_k_id=matmul:TYPE_Q3K,MOE_ID
            matmul_q3_k_small=matmul:TYPE_Q3K,BK16
            matmul_q3_k_id_small=matmul:TYPE_Q3K,MOE_ID,BK16
            matmul_q5_k=matmul:TYPE_Q5K
            matmul_q5_k_id=matmul:TYPE_Q5K,MOE_ID
            matmul_q5_k_small=matmul:TYPE_Q5K,BK16
            matmul_q5_k_id_small=matmul:TYPE_Q5K,MOE_ID,BK16
            matmul_iq2_s=matmul:TYPE_IQ2S
            matmul_iq2_s_id=matmul:TYPE_IQ2S,MOE_ID
            matmul_iq2_s_small=matmul:TYPE_IQ2S,BK16
            matmul_iq2_s_id_small=matmul:TYPE_IQ2S,MOE_ID,BK16
            matmul_iq2_xxs=matmul:TYPE_IQ2XXS
            matmul_iq2_xxs_id=matmul:TYPE_IQ2XXS,MOE_ID
            matmul_iq2_xxs_small=matmul:TYPE_IQ2XXS,BK16
            matmul_iq2_xxs_id_small=matmul:TYPE_IQ2XXS,MOE_ID,BK16
            silu_mul_sg=silu_mul:SIG_GATE
            moe_route_b=moe_route:BATCHED
            matvec_bf16=matvec_f16:BF16
            matvec_bf16_b=matvec_f16:BATCHED,BF16
            matvec_f16_n=matvec_q8_0_n:TYPE_F16
            matvec_bf16_n=matvec_q8_0_n:TYPE_F16,BF16
            matvec_f16_n2=matvec_q8_0_n:TYPE_F16,NT2
            matvec_bf16_n2=matvec_q8_0_n:TYPE_F16,BF16,NT2
            matvec_q4_k_n=matvec_k_n:Q4K
            matvec_q4_k_n2=matvec_k_n:Q4K,NT2
            matvec_q4_k_n_glu=matvec_k_n:Q4K,SWIGLU
            matvec_q4_k_n2_glu=matvec_k_n:Q4K,SWIGLU,NT2
            matvec_q4_k_n4=matvec_k_n:Q4K,NT4
            matvec_q4_k_n4_glu=matvec_k_n:Q4K,SWIGLU,NT4
            matvec_q6_k_n4=matvec_k_n:Q6K,NT4
            matvec_q6_k_n=matvec_k_n:Q6K
            matvec_q6_k_n2=matvec_k_n:Q6K,NT2)
        # Limits shared with the host, read from their one definition.
        set(LOCUS_VK_LIMITS
            ${CMAKE_SOURCE_DIR}/src/locus/backend/vulkan/limits.hpp)
        # Exactly one "<name> = N;" line, else configure fails; the
        # C++ side static_asserts the same values (context.cpp).
        function(locus_vk_limit name out)
            file(STRINGS ${LOCUS_VK_LIMITS} _lines
                 REGEX "${name} = [0-9]+;")
            list(LENGTH _lines _n)
            if(NOT _n EQUAL 1)
                message(FATAL_ERROR
                    "${name}: expected one definition in limits.hpp, "
                    "found ${_n}")
            endif()
            string(REGEX MATCH "${name} = ([0-9]+)" _m "${_lines}")
            set(${out} "${CMAKE_MATCH_1}" PARENT_SCOPE)
        endfunction()
        locus_vk_limit(kAttnPartMax LOCUS_ATTN_PART_MAX)
        locus_vk_limit(kAttnDecodeQMax LOCUS_ATTN_DECODE_Q_MAX)
        locus_vk_limit(kAttnGrpDvMax LOCUS_ATTN_GRP_DV_MAX)
        message(STATUS "locus Vulkan kernels: ATTN_PART_MAX "
                       "${LOCUS_ATTN_PART_MAX}, ATTN_DECODE_Q_MAX "
                       "${LOCUS_ATTN_DECODE_Q_MAX}, ATTN_GRP_DV_MAX "
                       "${LOCUS_ATTN_GRP_DV_MAX}")
        set(SHADER_HDRS "")
        foreach(entry ${LOCUS_SHADERS})
            set(DEFS -DATTN_PART_MAX=${LOCUS_ATTN_PART_MAX}
                     -DATTN_DECODE_Q_MAX=${LOCUS_ATTN_DECODE_Q_MAX}
                     -DATTN_GRP_DV_MAX=${LOCUS_ATTN_GRP_DV_MAX})
            if(entry MATCHES "^([a-z0-9_]+)=([a-z0-9_]+):([A-Z0-9_,]+)$")
                set(shader ${CMAKE_MATCH_1})
                set(source ${CMAKE_MATCH_2})
                string(REPLACE "," ";-D" _vdefs "-D${CMAKE_MATCH_3}")
                list(APPEND DEFS ${_vdefs})
            else()
                set(shader ${entry})
                set(source ${entry})
            endif()
            set(SRC ${CMAKE_SOURCE_DIR}/src/locus/backend/vulkan/${source}.comp)
            set(HDR ${CMAKE_BINARY_DIR}/shaders/${shader}_spv.h)
            if(GLSLANG_VALIDATOR)
                add_custom_command(
                    OUTPUT ${HDR}
                    COMMAND ${CMAKE_COMMAND} -E make_directory
                            ${CMAKE_BINARY_DIR}/shaders
                    COMMAND ${GLSLANG_VALIDATOR} -V ${DEFS}
                            --vn locus_${shader}_spv
                            ${SRC} -o ${HDR}
                    DEPENDS ${SRC} ${LOCUS_VK_LIMITS}
                    COMMENT "Compiling ${source}.comp -> ${shader} SPIR-V")
            else()
                # glslc has no header emitter; wrap its -mfmt=c.
                add_custom_command(
                    OUTPUT ${HDR}
                    COMMAND ${CMAKE_COMMAND} -E make_directory
                            ${CMAKE_BINARY_DIR}/shaders
                    COMMAND ${GLSLC} --target-env=vulkan1.1
                            ${DEFS} -mfmt=c ${SRC}
                            -o ${CMAKE_BINARY_DIR}/shaders/${shader}_spv.inc
                    COMMAND ${CMAKE_COMMAND}
                            -DIN=${CMAKE_BINARY_DIR}/shaders/${shader}_spv.inc
                            -DOUT=${HDR}
                            -DVAR=locus_${shader}_spv
                            -P ${CMAKE_SOURCE_DIR}/cmake/wrap_spv.cmake
                    DEPENDS ${SRC} ${LOCUS_VK_LIMITS}
                    COMMENT "Compiling ${source}.comp -> ${shader} SPIR-V")
            endif()
            list(APPEND SHADER_HDRS ${HDR})
        endforeach()
        add_custom_target(locus_shaders DEPENDS ${SHADER_HDRS})
        add_dependencies(locus locus_shaders)
        target_include_directories(locus PRIVATE
            ${CMAKE_BINARY_DIR}/shaders)
        target_compile_definitions(locus PRIVATE
            LOCUS_HAS_VULKAN_KERNELS=1
            LOCUS_VK_SHADER_ATTN_PART_MAX=${LOCUS_ATTN_PART_MAX}
            LOCUS_VK_SHADER_ATTN_DECODE_Q_MAX=${LOCUS_ATTN_DECODE_Q_MAX}
            LOCUS_VK_SHADER_ATTN_GRP_DV_MAX=${LOCUS_ATTN_GRP_DV_MAX})
        message(STATUS "locus Vulkan kernels: enabled")
    else()
        message(STATUS
            "locus Vulkan kernels: no shader compiler found")
    endif()
else()
    message(STATUS "locus Vulkan: not found, GPU backend disabled")
endif()

# ----------------------------------------------------------------
# CUDA (optional): when a toolkit is present, compile the .cu matvec
# variant and define LOCUS_HAS_CUDA so registry.cpp links the real
# kernels instead of the scalar stub. Absent a toolkit, cuda_stub.cpp
# supplies the fallbacks and the backend reports itself unusable.
# sm_50 (Maxwell, e.g. GTX 750 Ti) still compiles in the CUDA 12.x
# series; a 12.x binary runs on driver >=525 via minor-version compat.
# ----------------------------------------------------------------
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    if(NOT DEFINED CMAKE_CUDA_COMPILER)
        set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
    endif()
    enable_language(CUDA)
    # A distro nvcc may use an older GCC as its host compiler than the
    # C++ one (Ubuntu 26.04: nvcc 12.4 takes GCC 13, the system g++ is
    # 15). CMake then puts that GCC's own library directory on every
    # link line, so the older libstdc++ meets objects built by the newer
    # GCC (undefined __cxa_call_terminate). The C++ link already has its
    # own libstdc++, which also serves the CUDA objects (libstdc++ is
    # backward compatible), so drop the CUDA host GCC's directory
    # (#1278). Only for an older major version: a newer host GCC's
    # objects may need what the older libstdc++ lacks, and one major
    # version shares one directory with the C++ GCC. CMake before 3.31
    # sets no CMAKE_CUDA_HOST_COMPILER_ID / _VERSION, so it skips this.
    string(REGEX MATCH "^[0-9]+" locus_cuda_gcc
           "${CMAKE_CUDA_HOST_COMPILER_VERSION}")
    string(REGEX MATCH "^[0-9]+" locus_cxx_gcc
           "${CMAKE_CXX_COMPILER_VERSION}")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
       CMAKE_CUDA_HOST_COMPILER_ID STREQUAL "GNU" AND
       locus_cuda_gcc LESS locus_cxx_gcc)
        list(FILTER CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES EXCLUDE
             REGEX "/gcc/[^/]+/${locus_cuda_gcc}$")
        message(STATUS "locus CUDA: host GCC ${locus_cuda_gcc} is older "
            "than the C++ GCC ${locus_cxx_gcc}; its library directory is "
            "left off the link")
    endif()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    target_sources(locus PRIVATE
        src/locus/backend/cuda/cuda_attend.cu
        src/locus/backend/cuda/cuda_conv.cu
        src/locus/backend/cuda/cuda_matvec.cu
        src/locus/backend/cuda/cuda_profile.cu
        src/locus/backend/cuda/cuda_seq.cu)
    # The GPU targets: sm_50 by default (any card JITs its compute_50
    # PTX); "61" or "50;61" builds Pascal code too, whose int8 dots take
    # __dp4a (dot4_i8 in cuda_matvec.cu).
    set(LOCUS_CUDA_ARCHITECTURES "50" CACHE STRING
        "CUDA_ARCHITECTURES for the locus kernels")
    set_target_properties(locus PROPERTIES
        CUDA_ARCHITECTURES "${LOCUS_CUDA_ARCHITECTURES}")
    target_compile_definitions(locus PRIVATE LOCUS_HAS_CUDA=1)
    target_compile_options(locus PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>)
    # The driver API (libcuda, which the runtime loads anyway) for the KV
    # mirror's virtual memory: reserved whole, backed as blocks fill
    # (i#1411).
    target_link_libraries(locus PRIVATE CUDA::cudart CUDA::cuda_driver)
    message(STATUS
        "locus CUDA: found (${CUDAToolkit_VERSION}), "
        "architectures ${LOCUS_CUDA_ARCHITECTURES}")
    # cuBLAS, a CUDA toolkit library (nothing vendored): the prefill GEMM
    # of chunks of 32 tokens or more (i#1200). Without it, CUDA prefill
    # runs the tile kernels.
    if(TARGET CUDA::cublas)
        target_link_libraries(locus PRIVATE CUDA::cublas)
        target_compile_definitions(locus PRIVATE LOCUS_HAS_CUBLAS=1)
        message(STATUS "locus CUDA: cuBLAS found, prefill GEMM on")
    else()
        message(STATUS
            "locus CUDA: cuBLAS not found, prefill on the tile kernels")
    endif()
else()
    message(STATUS "locus CUDA: not found, GPU backend disabled")
endif()

# The disk prefix key's digest of what computes KV (i#1180), made at
# build time so an edit changes it: every source under src/locus (the
# kernels, the forward, the engine's prefill chunking), CMakeLists.txt
# (each kernel variant's flags) and the build's configuration (the
# compiler and its version, the build type, the C++ flags, the shader
# compiler), written here only when it changes.
file(GLOB_RECURSE LOCUS_COMPUTE_SOURCES CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/src/locus/*)
string(TOUPPER "${CMAKE_BUILD_TYPE}" LOCUS_BUILD_TYPE_UPPER)
set(LOCUS_BUILD_CONFIG
    "cxx ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\n")
string(APPEND LOCUS_BUILD_CONFIG
    "type ${CMAKE_BUILD_TYPE}\n"
    "flags ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${LOCUS_BUILD_TYPE_UPPER}}\n"
    "system ${CMAKE_SYSTEM_PROCESSOR} ${CMAKE_SYSTEM_NAME}\n")
if(CMAKE_OBJCXX_COMPILER_ID)
    string(APPEND LOCUS_BUILD_CONFIG
        "objcxx ${CMAKE_OBJCXX_COMPILER_ID} ${CMAKE_OBJCXX_COMPILER_VERSION}\n")
endif()
if(CMAKE_CUDA_COMPILER_ID)
    string(APPEND LOCUS_BUILD_CONFIG
        "cuda ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\n"
        "cuda_flags ${CMAKE_CUDA_FLAGS}\n")
    # Whether CUDA prefill chunks of 32+ tokens run cuBLAS's GEMM, whose
    # K/V bits differ from the tile's (i#1200): a target definition, so
    # the flags above do not show it.
    if(TARGET CUDA::cublas)
        string(APPEND LOCUS_BUILD_CONFIG "cublas on ${CUDAToolkit_VERSION}\n")
    else()
        string(APPEND LOCUS_BUILD_CONFIG "cublas off\n")
    endif()
endif()
foreach(tool IN ITEMS GLSLANG_VALIDATOR GLSLC)
    if(${tool})
        execute_process(COMMAND ${${tool}} --version
                        OUTPUT_VARIABLE ver ERROR_QUIET
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
        string(APPEND LOCUS_BUILD_CONFIG "${tool} ${ver}\n")
    endif()
endforeach()
set(LOCUS_BUILD_CONFIG_FILE
    ${CMAKE_BINARY_DIR}/generated/locus/engine/build_config.txt)
# Rewritten only when it changes, so the digest reruns on a
# reconfigure that changed the compiler or the flags.
file(CONFIGURE OUTPUT ${LOCUS_BUILD_CONFIG_FILE}
     CONTENT "${LOCUS_BUILD_CONFIG}")
set(LOCUS_COMPUTE_DIGEST
    ${CMAKE_BINARY_DIR}/generated/locus/engine/compute_digest.hpp)
add_custom_command(
    OUTPUT ${LOCUS_COMPUTE_DIGEST}
    COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_SOURCE_DIR}
            -DCONFIG=${LOCUS_BUILD_CONFIG_FILE}
            -DOUT=${LOCUS_COMPUTE_DIGEST}
            -P ${CMAKE_SOURCE_DIR}/cmake/compute_digest.cmake
    DEPENDS ${LOCUS_COMPUTE_SOURCES} ${LOCUS_BUILD_CONFIG_FILE}
            ${CMAKE_SOURCE_DIR}/CMakeLists.txt
            ${CMAKE_SOURCE_DIR}/cmake/compute_digest.cmake
    COMMENT "Digest of what computes KV")
add_custom_target(locus_compute_digest DEPENDS ${LOCUS_COMPUTE_DIGEST})
add_dependencies(locus locus_compute_digest)
target_include_directories(locus PRIVATE ${CMAKE_BINARY_DIR}/generated)

enable_testing()
add_subdirectory(tests)
