---
name: build
description: Configure and build locus (CMake, Release by default).
  Use whenever the user asks to build, compile, or after source or
  CMake changes need verification.
---

# Build locus

The same two commands build on every platform:

    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j2

Jobs: `-j2` (two jobs) everywhere, except `-j1` on a 4 GB Raspberry Pi
(one translation unit peaks near 900 MB there). NEVER use a bare `-j`
(unlimited jobs): it ran 40+ compilers, filled swap and stalled a host.
Do not use a larger `-jN` either. Both lines are allowlisted in
`.claude/settings.json` (the `cmake --build build*` wildcard covers
`-j2` and `-j1`), so builds do not re-prompt; run them plain (do NOT
pipe through `grep`, which adds an un-allowlisted pipeline stage and
re-prompts). On a host that also runs other work (a miner, a node),
`nice -n 19` keeps the build from starving it.

- Configure output reports detected SIMD variants and whether the
  Vulkan loader was found; mention both if the user asked about
  capabilities.
- A Debug build goes in a separate tree: `-B build-debug
  -DCMAKE_BUILD_TYPE=Debug`. Release-only in practice on all hosts.
- The build must stay warning-clean under -Wall -Wextra -Wpedantic;
  treat new warnings as failures to fix, not to ignore. GCC warns
  where clang does not (e.g. designated-init
  missing-field-initializers); keep it clean for both.
- `compile_commands.json` is symlinked at the repo root for clangd;
  it regenerates on configure.

## Per-platform toolchain (optional GPU backends)

Backends are auto-detected at configure; a missing one just disables
that backend, the build still succeeds. Confirmed recipes:

- macOS on Apple silicon (arm64): NEON, Metal and Vulkan (MoltenVK).
  No env needed. No CUDA.
- Raspberry Pi 5 (arm64, Debian 12): NEON + Vulkan (Mesa V3DV). Stock
  apt packages, no SDK paths. No CUDA.
- x86-64 Linux with an NVIDIA GPU: SSE4/AVX2 + CUDA.
  - Make nvcc discoverable: export `CUDACXX=/usr/local/cuda/bin/nvcc`
    (or put `/usr/local/cuda/bin` on PATH) so
    `find_package(CUDAToolkit)` resolves.
  - GPU targets: `-DLOCUS_CUDA_ARCHITECTURES=<sm>` (default `50`, which
    any card runs as JIT'd PTX; `61` for a Pascal card such as a GT
    1030). `CMAKE_CUDA_ARCHITECTURES` is ignored.
  - When the distro's default g++ is newer than nvcc's host GCC
    (Ubuntu 26.04: g++ 15, nvcc takes 13), the default g++ still
    links: with CMake 3.31 or newer, CMakeLists.txt leaves the older
    GCC's library directory off the link ("host GCC 13 is older than
    the C++ GCC 15"). With an older CMake the link fails
    (`__cxa_call_terminate`); then build all C++ with the older GCC:
    `CXX=g++-13 CC=gcc-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13`.
  - Without the Vulkan dev headers, configure reports "locus Vulkan:
    not found, GPU backend disabled" and skips that backend; expected,
    not an error.
- Shaders: CMake uses `glslc` when present and falls back to
  `glslangValidator` automatically; either satisfies the shader
  custom-command.
