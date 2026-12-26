// The SSE4 kernels built again with AVX, for x86-64 CPUs that have AVX
// but not AVX2 (Sandy Bridge, Ivy Bridge). The registry picks these
// when sys::detect() reports AVX. AVX re-encodes the 128-bit code (VEX:
// three operands, fewer register copies), and the batched Q8_0 row
// kernel keeps its two 4-lane float sums in one 256-bit register, the
// same adds in the same lanes. So the results equal the SSE4 build's
// bit for bit.
//
// The file keeps the baseline flags: only the functions of
// matvec_sse4.cpp get the SSE4.1 + AVX target (a target pragma opened
// after every header is in), so the inline copies of header and
// standard-library functions this TU emits carry no SSE4.1 or AVX
// instructions into code that runs on a CPU without them (the linker
// keeps one copy of each).

#include "locus/backend/variants.hpp"

#if defined(__x86_64__) && defined(LOCUS_HAS_SSE4_VARIANT)

#include <immintrin.h>
#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

#include "iq_grids.h"

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.1,avx"))), \
                             apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("sse4.1,avx")
#endif

#define LOCUS_SSE4_AVX_VARIANT 1
#include "matvec_sse4.cpp"

#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#endif  // __x86_64__ && LOCUS_HAS_SSE4_VARIANT
