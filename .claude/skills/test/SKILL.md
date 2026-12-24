---
name: test
description: Build and run the locus Catch2 unit tests. Use after
  any code change, before commits, or when the user asks to run or
  fix tests.
---

# Test locus

    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j2 --target locus_tests
    ./build/tests/locus_tests

- Build jobs as the build skill says: `-j2`, `-j1` on a 4 GB
  Raspberry Pi, never a bare `-j`.

- Run a subset with a tag filter: `./build/tests/locus_tests
  "[kv]"` (tags: [sanity], [kv], [sys], [gguf], [tok], [ops],
  [backend], [engine], [server], [vulkan], [pipeline], [mp], [e2e];
  keep this list current as suites are added).
- [mp] spawns real locus-stage processes (multi-server driver chain);
  it needs the test model and the locus-stage binary built.
- [e2e] needs the ~1 MB test model: `scripts/tests/fetch-test-model.sh`
  (gitignored under tests/models/; tests SKIP if absent). Larger
  optional models (llama-3.2-1b Q8_0/Q4_K_M, deepseek-v2-lite)
  enable more goldens; [deepseek] alone takes ~2 min of CPU.
- On the x86 host with the GTX 750 Ti (docs/HOSTS.md), run every
  test and tool with `VK_LOADER_DRIVERS_DISABLE='*'`: Vulkan compute
  on that card faulted (Xid 13) and froze the host, so its runs leave
  Vulkan to the Apple and Pi hosts. A Vulkan section running there is
  a bug in the setup: stop the run.
- Every new component gets its own `tests/test_<name>.cpp`,
  registered in `tests/CMakeLists.txt`, using the vendored Catch2
  (`#include "catch_amalgamated.hpp"`).
- All tests must pass before any commit. If a test is flaky, that
  is a bug to fix now, not to retry.
