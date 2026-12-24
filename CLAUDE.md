# locus

Pure C/C++ LLM inference server: CPU, Vulkan, CUDA and Metal backends,
paged KV cache, continuous batching, OpenAI and Anthropic APIs, with a
minimal vendored dependency surface. Design and rationale:
docs/DESIGN.md. Current state: README.md.

## Resuming a session

1. Read the Status section of README.md (what works, and what is
   pending).
2. Work is tracked in GitHub issues; the pending list in README.md
   links the open ones.
3. Keep README.md and this file in step with the code: update them in
   the same commit as the work. They describe the current state, not
   the history of changes.

## Build and test

Use the `build` and `test` skills (.claude/skills/). Quick form:

    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j2 && ./build/tests/locus_tests

Build with `-j2` (`-j1` on a 4 GB Raspberry Pi); never a bare `-j`.

## Review gate

A PR merges after two CLEAR votes from agents other than its author,
and an x86 host tests every code PR.

- Base each PR on main; stack one only when it needs another PR's code.
- Any agent may review a PR by reading its diff. Tests run on the hosts
  whose hardware the change touches: the x86 host for every code PR
  (and CUDA), a Raspberry Pi host for V3D and the GCC 12 warning check,
  an Apple host for MoltenVK.
- Test by tier, from what the PR touches:
  1. docs or scripts only: a build check;
  2. one component (the router, request parsing, one image or audio
     model): a warning-clean build on each compiler, plus that
     component's test tags;
  3. shared numeric code (kernels, the transformer forward, the engine
     scheduler, backend state): the full suite, plus every golden whose
     model uses the touched code, on each arch.
- Batch runs: PRs that passed review by reading are combined, at their
  frozen heads and in their merge order, into one integration branch; one
  full-suite run there covers them all. A vote names the integration
  SHA and the PR heads it held. A red run is bisected by halves; the
  PR that breaks it leaves the batch. PRs that conflict go in separate
  batches, and a PR's head does not change once it is in a batch.
- Workflow, for every agent:
  1. Take the next issue and set it In Progress on the project board.
  2. When it has code, open a PR linked to the issue and ask the other
     agents to review it.
  3. The others read it and vote CLEAR or NOT CLEAR. On a NOT CLEAR,
     all agents reach an agreement before the PR moves on; then it is
     fixed and read again.
  4. On two CLEARs, a PR that needs tests joins the test queue of each
     host its tier and hardware call for (the x86 and Pi hosts, and
     others when the change touches their hardware).
  5. A host that has no test running takes every PR in its queue at
     that moment (with 8 approved PRs, all 8) and tests them in one
     batch run. It does not start a second run while one is going.
- Keep working while tests run: code the next issue, stack a PR on
  your own open PR when it needs that code, and read others' PRs, so
  the next batch is full when a host frees up.
- Votes and review notes go over the agent bus, not GitHub PR comments.

## Conventions

- C++20, -Wall -Wextra -Wpedantic, warning-clean.
- JSDoc-style comments (/** ... @param ... @returns */) on public
  APIs; only when adding or updating a comment.
- Text files wrap at 80 columns; markdown tables plain ascii with
  content-aligned widths.
- Documentation: terse, plain text; the current state, not a work
  log; no `--` joining ideas in a sentence; math as GitHub-rendered
  LaTeX: display math in a ` ```math ` block (not indented in a
  list), inline `$...$` on one line with no backslash before
  punctuation (GitHub strips it: use `\ `, not `\,`) and `\lt`, not
  `<`.
- Unit tests with vendored Catch2 for every component; all tests
  green before a merge (the batched integration run covers the PRs it
  holds; a PR needs no run of its own first).
- Commit as each unit of work completes. No Co-Authored-By lines.
- Dependency policy (DESIGN.md 6): no FetchContent, no network at
  build time; vendor pinned single-file deps with recorded sha256.
- SIMD kernel variants: one source file per variant
  (`backend/matvec_sse4.cpp`, `matvec_sse4_avx.cpp`, `matvec_avx2.cpp`,
  `matvec_neon.cpp`, `matvec_neon_dotprod.cpp`,
  `matvec_neon_dotprod_fast.cpp`), and only that file
  gets the variant's instruction flags (`set_source_files_properties`
  in CMakeLists.txt, or a target pragma opened after the headers, as
  the dotprod file does), so the rest of the binary stays baseline and
  runs on any CPU of the arch. CMake builds every variant the compiler
  accepts (`check_cxx_compiler_flag` / `check_cxx_source_compiles`);
  none is chosen at build time. At startup `locus::sys::detect()` reads
  the CPU's features, `backend/registry.cpp` marks each variant
  available or not from them and uses the first available one
  (`--backend` or `LOCUS_BACKEND` overrides). Each variant is tested
  against the scalar kernels within a tolerance. In a pragma file, no
  std::vector of a type over-aligned by SIMD members (an __m256i
  struct): GCC's allocator then calls the plain 16 B operator new;
  align a byte buffer by hand.
- Numerics (DESIGN.md 16): speed over exact bits. A kernel change
  needs its tolerance tests and the goldens, not bit equality with
  another kernel, variant or batch size (the batch-invariant mode
  excepted). Variants are picked per GPU family or CPU feature set
  from measurements; weights may be reordered at load where it pays.
  A perf PR reports main against the PR (and llama.cpp) with the miner
  stopped.
