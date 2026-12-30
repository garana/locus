// Device primitives of the CUDA forward (i#517): rmsnorm, RoPE and add
// equal the host ops bit for bit; the device matvecs equal matvec_cuda.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/variants.hpp"

using namespace locus::backend;
using locus::gguf::TensorType;

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) !=
            std::bit_cast<std::uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

std::vector<float> random_floats(std::size_t n, std::uint32_t seed,
                                 float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = d(rng);
    }
    return v;
}

/** A device buffer for one test, freed at scope exit. */
struct Dev {
    float* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t count) : p(cuda_dev_alloc(count)), n(count) {
        REQUIRE(p != nullptr);
    }
    Dev(const std::vector<float>& h) : Dev(h.size()) {
        REQUIRE(cuda_dev_upload(p, h.data(), n));
    }
    ~Dev() { cuda_dev_free(p); }
    std::vector<float> get() const {
        std::vector<float> h(n);
        REQUIRE(cuda_dev_download(h.data(), p, n));
        return h;
    }
};

/**
 * Random-but-sane rows of a Q4_K, Q6_K, Q8_0, IQ4_NL or IQ4_XS weight
 * (random bytes, bounded f16 scales), as test_cpu_ops does.
 * @param cols A multiple of the type's block size (256, or 32 for
 *     Q8_0 and IQ4_NL).
 */
std::vector<std::byte> quant_rows(TensorType t, std::uint32_t rows,
                                  std::uint32_t cols, std::uint32_t seed) {
    const std::size_t bytes = t == TensorType::kQ4_K    ? 144
                              : t == TensorType::kQ5_K   ? 176
                              : t == TensorType::kQ6_K   ? 210
                              : t == TensorType::kQ8_0   ? 34
                              : t == TensorType::kIQ4_XS ? 136
                                                         : 18;
    const std::uint32_t per =
        t == TensorType::kIQ4_NL || t == TensorType::kQ8_0 ? 32 : 256;
    const std::size_t blocks = std::size_t{rows} * (cols / per);
    std::vector<std::byte> w(blocks * bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte_d(rng));
    }
    const std::uint16_t d = f32_to_f16(0.01f), dmin = f32_to_f16(0.005f);
    for (std::size_t b = 0; b < blocks; ++b) {
        if (t == TensorType::kQ6_K) {
            // ql, qh and the int8 scales are any bytes; d comes last.
            std::memcpy(w.data() + b * bytes + 208, &d, 2);
            continue;
        }
        std::memcpy(w.data() + b * bytes, &d, 2);
        if (t == TensorType::kQ4_K || t == TensorType::kQ5_K) {
            std::memcpy(w.data() + b * bytes + 2, &dmin, 2);
        }
    }
    return w;
}

}  // namespace

TEST_CASE("cuda device rmsnorm / rope / add equal the host ops",
          "[cuda][device]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    constexpr std::uint32_t n = 2048, tokens = 3;
    const auto x = random_floats(std::size_t{n} * tokens, 1, 3.0f);
    const auto w = random_floats(n, 2);
    {
        Dev dx(x), dw(w), dout(x.size());
        REQUIRE(cuda_dev_rmsnorm(dx.p, dw.p, 1e-5f, dout.p, n, tokens));
        REQUIRE(cuda_dev_finish());
        std::vector<float> ref(x.size());
        for (std::uint32_t t = 0; t < tokens; ++t) {
            rmsnorm({x.data() + t * n, n}, w, 1e-5f,
                    {ref.data() + t * n, n});
        }
        // The device sums the squares by a block tree (i#1254), the host
        // in index order: close, not bit for bit (DESIGN 16).
        const auto got = dout.get();
        for (std::size_t i = 0; i < ref.size(); ++i) {
            REQUIRE(got[i] ==
                    Catch::Approx(ref[i]).epsilon(1e-5).margin(1e-6));
        }
    }
    {
        // 32 heads of 64 at three positions, llama3-style factors.
        constexpr std::uint32_t heads = 32, hd = 64;
        const auto q = random_floats(std::size_t{heads} * hd * tokens, 3);
        std::vector<float> factors(hd / 2);
        for (std::uint32_t i = 0; i < hd / 2; ++i) {
            factors[i] = 1.0f + 0.25f * static_cast<float>(i % 5);
        }
        const std::uint32_t pos[tokens] = {0, 17, 4093};
        std::vector<float> cs(std::size_t{hd} * tokens);
        std::vector<float> ref = q;
        for (std::uint32_t t = 0; t < tokens; ++t) {
            rope_norm_table(hd, pos[t], 500000.0f, factors,
                            {cs.data() + t * hd, hd});
            rope_norm({ref.data() + std::size_t{t} * heads * hd, heads * hd},
                      heads, hd, pos[t], 500000.0f, factors);
        }
        Dev dq(q), dcs(cs);
        REQUIRE(cuda_dev_rope(dq.p, dcs.p, heads, hd, heads * hd, tokens));
        REQUIRE(cuda_dev_finish());
        REQUIRE(same_bits(dq.get(), ref));
    }
    {
        const auto y = random_floats(x.size(), 4);
        Dev dx(x), dy(y);
        REQUIRE(cuda_dev_add(dx.p, dy.p, x.size()));
        REQUIRE(cuda_dev_finish());
        std::vector<float> ref = x;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            ref[i] += y[i];
        }
        REQUIRE(same_bits(dx.get(), ref));
    }
    {
        // silu_mul uses the device expf: close to the host's, not equal.
        const auto g = random_floats(8192, 5, 6.0f);
        const auto u = random_floats(8192, 6);
        Dev dg(g), du(u);
        REQUIRE(cuda_dev_silu_mul(dg.p, du.p, g.size()));
        REQUIRE(cuda_dev_finish());
        std::vector<float> ref(g.size());
        silu_mul(g, u, ref);
        const auto got = dg.get();
        for (std::size_t i = 0; i < ref.size(); ++i) {
            REQUIRE(got[i] == Catch::Approx(ref[i]).epsilon(1e-6).margin(1e-7));
        }
    }
}

TEST_CASE("cuda device matvecs equal matvec_cuda", "[cuda][device]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    // 37 rows; 2048 columns (IQ4_NL: two full 32-block passes).
    constexpr std::uint32_t rows = 37, cols = 8 * 256;
    // 40 tokens: one 32-token batch launch and a partial one.
    constexpr std::uint32_t n = 40;
    const auto x = random_floats(std::size_t{n} * cols, 8);
    for (const TensorType type :
         {TensorType::kQ4_K, TensorType::kQ5_K, TensorType::kQ6_K,
          TensorType::kQ8_0, TensorType::kIQ4_NL, TensorType::kIQ4_XS}) {
        INFO("type " << static_cast<int>(type));
        // w's address may repeat across types; the pool keys by address.
        cuda_pool_reset();
        const auto wb = quant_rows(type, rows, cols, 7);
        const Mat m{type, wb.data(), rows, cols};
        std::vector<float> ref(std::size_t{n} * rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            matvec_cuda(m, {x.data() + std::size_t{t} * cols, cols},
                        {ref.data() + std::size_t{t} * rows, rows});
        }
        {
            Dev dx(x), dout(ref.size());
            for (std::uint32_t t = 0; t < n; ++t) {
                REQUIRE(cuda_dev_matvec(m, dx.p + std::size_t{t} * cols,
                                        dout.p + std::size_t{t} * rows));
            }
            REQUIRE(cuda_dev_finish());
            REQUIRE(same_bits(dout.get(), ref));
        }
        // 13 and 31 tokens too: the Q4_K, Q5_K and Q6_K prefill tile (8
        // tokens a warp, i#1195) then ends in a partial tile, as 37 rows
        // do. From 32 tokens the tile types and IQ4_XS run a GEMM
        // (dequantize plus cuBLAS, i#1200, i#1422) where cuBLAS is built
        // in: its own sum order, so close to the per-token kernel, not
        // its bits (the random rows cancel to small sums, so about 1e-4
        // apart; a wrong dequantize would be about 1 apart).
        const bool gemm_type = type == TensorType::kQ4_K ||
                               type == TensorType::kQ5_K ||
                               type == TensorType::kQ6_K ||
                               type == TensorType::kQ8_0 ||
                               type == TensorType::kIQ4_XS;
        for (const std::uint32_t nb : {n, 13u, 31u}) {
            INFO("tokens " << nb);
            const std::vector<float> xb(x.begin(),
                                        x.begin() + std::size_t{nb} * cols);
            const std::vector<float> want(ref.begin(),
                                          ref.begin() + std::size_t{nb} * rows);
            Dev dx(xb), dout(want.size()), scratch(std::size_t{rows} * 32);
            REQUIRE(cuda_dev_matvec_batch(m, dx.p, dout.p, nb, scratch.p));
            REQUIRE(cuda_dev_finish());
            const auto got = dout.get();
            if (gemm_type && nb >= 32) {
                // The GEMM runs f32 activations; Q8_0's per-token kernel
                // runs Q8_0 ones (i#1254), about 0.1 apart here, so its
                // GEMM is held to the CPU's f32 matvec instead.
                std::vector<float> ref32 = want;
                if (type == TensorType::kQ8_0 && cuda_q8_int8_on()) {
                    for (std::uint32_t t = 0; t < nb; ++t) {
                        matvec(m, {xb.data() + std::size_t{t} * cols, cols},
                               {ref32.data() + std::size_t{t} * rows, rows});
                    }
                }
                for (std::size_t i = 0; i < got.size(); ++i) {
                    REQUIRE(got[i] ==
                            Catch::Approx(ref32[i]).epsilon(1e-3).margin(1e-3));
                }
            } else {
                REQUIRE(same_bits(got, want));
            }
        }
    }
    cuda_pool_reset();
}

TEST_CASE("cuda prefill GEMMs on two threads keep their own weights",
          "[cuda][device]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    // i#1200: each GEMM dequantizes its weight into its own call's
    // scratch, so two threads at once (two engines) each get their own
    // product, the bits of a run alone. With one shared buffer, one
    // thread's GEMM could read the other's weight.
    constexpr std::uint32_t rows = 256, cols = 8 * 256, n = 48;
    const auto x = random_floats(std::size_t{n} * cols, 21);
    std::vector<std::vector<std::byte>> wb;
    std::vector<std::vector<float>> alone(2);
    for (std::uint32_t k = 0; k < 2; ++k) {
        wb.push_back(quant_rows(TensorType::kQ4_K, rows, cols, 30 + k));
    }
    const auto run = [&](std::uint32_t k) {
        const Mat m{TensorType::kQ4_K, wb[k].data(), rows, cols};
        Dev dx(x), dout(std::size_t{n} * rows),
            scratch(std::size_t{rows} * 32);
        bool ok = cuda_dev_matvec_batch(m, dx.p, dout.p, n, scratch.p) &&
                  cuda_dev_finish();
        return ok ? dout.get() : std::vector<float>{};
    };
    for (std::uint32_t k = 0; k < 2; ++k) {
        alone[k] = run(k);
        REQUIRE(alone[k].size() == std::size_t{n} * rows);
    }
    REQUIRE_FALSE(same_bits(alone[0], alone[1]));  // two distinct weights
    for (int rep = 0; rep < 20; ++rep) {
        std::vector<float> got[2];
        std::thread t1([&] { got[1] = run(1); });
        got[0] = run(0);
        t1.join();
        INFO("rep " << rep);
        REQUIRE(same_bits(got[0], alone[0]));
        REQUIRE(same_bits(got[1], alone[1]));
    }
    cuda_pool_reset();
}

TEST_CASE("cuda host prefill GEMMs keep one dequant buffer",
          "[cuda][device]") {
    if (!cuda_backend_usable() || !cuda_gemm_takes(TensorType::kQ4_K) ||
        !cuda_prefill_gemm_on() || cuda_gemm_tight()) {
        SKIP("no usable CUDA device or no prefill GEMM");
    }
    // i#1904: on the host path run_tile holds a scratch lease while
    // launch_gemm takes a second. Taken from the front of the free list,
    // the two sets traded roles on each call, so the second call grew
    // the other set's slot 0 to the dequant size too.
    constexpr std::uint32_t rows = 512, cols = 8 * 256, n = 48;
    const auto x = random_floats(std::size_t{n} * cols, 19);
    const auto w = quant_rows(TensorType::kQ4_K, rows, cols, 1904);
    const Mat m{TensorType::kQ4_K, w.data(), rows, cols};
    cuda_pool_reset();
    cuda_scratch_trim();  // no set holds a dequant buffer yet
    auto& gm = gpu_metrics(GpuApi::kCuda);
    const std::int64_t before = gm.held(MemKind::kScratch);
    std::vector<float> first(std::size_t{rows} * n);
    matvec_batch_cuda(m, x, first, n);
    const std::int64_t held = gm.held(MemKind::kScratch);
    // The GEMM ran: one set grew slot 0 to the dequantized weight.
    REQUIRE(held - before >= std::int64_t{rows} * cols * 4);
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<float> got(first.size());
        matvec_batch_cuda(m, x, got, n);
        INFO("rep " << rep);
        REQUIRE(same_bits(got, first));
        CHECK(gm.held(MemKind::kScratch) == held);
    }
    cuda_pool_reset();
}

TEST_CASE("cuda host prefill of IQ4_XS takes the GEMM", "[cuda][device]") {
    if (!cuda_backend_usable() || !cuda_gemm_takes(TensorType::kIQ4_XS) ||
        !cuda_prefill_gemm_on() || cuda_gemm_tight()) {
        SKIP("no usable CUDA device or no prefill GEMM");
    }
    // i#1905: the host batch path (a model the CUDA forward does not
    // take) tried the GEMM only for BF16 / F16, so IQ4_XS ran the batch
    // kernel, which equals the per-token kernel bit for bit. Through the
    // GEMM the sum order differs: within rounding of the per-token
    // result, and not its bits.
    constexpr std::uint32_t rows = 256, cols = 8 * 256, n = 48;
    const auto x = random_floats(std::size_t{n} * cols, 1905);
    const auto w = quant_rows(TensorType::kIQ4_XS, rows, cols, 19051);
    const Mat m{TensorType::kIQ4_XS, w.data(), rows, cols};
    cuda_pool_reset();
    std::vector<float> got(std::size_t{rows} * n), tok(rows);
    matvec_batch_cuda(m, x, got, n);
    std::vector<float> want(got.size());  // row-major, as got
    double ss = 0.0;
    for (std::uint32_t t = 0; t < n; ++t) {
        matvec_cuda(m, {x.data() + std::size_t{t} * cols, cols}, tok);
        for (std::uint32_t r = 0; r < rows; ++r) {
            want[std::size_t{r} * n + t] = tok[r];
            ss += double(tok[r]) * tok[r];
        }
    }
    const double tol = 1e-4 * std::sqrt(ss / double(want.size())) + 1e-6;
    for (std::size_t i = 0; i < got.size(); ++i) {
        INFO("i " << i);
        REQUIRE(std::abs(double(got[i]) - want[i]) <= tol);
    }
    CHECK_FALSE(same_bits(got, want));  // the GEMM ran, not the kernel
    cuda_pool_reset();
}

TEST_CASE("cuda q8_0 activation quantizer equals the CPU's",
          "[cuda][device]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    // i#1254: the device quantizer takes quantize_block32_act's rule, so
    // the scales and quants are the CPU's bit for bit. Random blocks of
    // three sizes, then the edges: all zero, values exactly halfway
    // between two quants (round to nearest even), an amax so small that
    // 1 / d overflows (every quant 0), a NaN and an infinity.
    std::vector<float> x;
    for (const float scale : {1.0f, 37.0f, 1e-3f}) {
        const auto r = random_floats(32 * 16, 11, scale);
        x.insert(x.end(), r.begin(), r.end());
    }
    x.insert(x.end(), 32, 0.0f);
    for (int j = 0; j < 32; ++j) {
        // amax 127 gives d = 1, so j + 0.5 sits halfway.
        x.push_back(j == 0 ? 127.0f : static_cast<float>(j % 20) + 0.5f);
    }
    for (int j = 0; j < 32; ++j) {
        x.push_back(j % 2 == 0 ? 1e-38f : -5e-39f);
    }
    for (int j = 0; j < 32; ++j) {
        x.push_back(j == 3 ? std::numeric_limits<float>::quiet_NaN()
                           : 0.25f * static_cast<float>(j));
    }
    for (int j = 0; j < 32; ++j) {
        x.push_back(j == 7 ? std::numeric_limits<float>::infinity()
                           : 0.5f * static_cast<float>(j));
    }
    // All NaN: the CPU's max starts at 0 and drops NaN, so d is 0.
    x.insert(x.end(), 32, std::numeric_limits<float>::quiet_NaN());
    const std::size_t nb = x.size() / 32;
    std::vector<float> d(nb), cd(nb);
    std::vector<std::int8_t> q(x.size()), cq(x.size());
    REQUIRE(cuda_quantize_q8_0_act(x, d.data(), q.data()));
    quantize_activation_q8_0(x, cd.data(), cq.data());
    for (std::size_t b = 0; b < nb; ++b) {
        INFO("block " << b);
        REQUIRE(std::bit_cast<std::uint32_t>(d[b]) ==
                std::bit_cast<std::uint32_t>(cd[b]));
        for (std::size_t j = 0; j < 32; ++j) {
            INFO("element " << j);
            REQUIRE(q[b * 32 + j] == cq[b * 32 + j]);
        }
    }
}

// i#1197: the Q8_0 decode kernel takes two rows a warp and copies a
// pass with 16-byte loads when a row is 16-byte aligned, 16-bit ones
// when not, and a short loop for a last pass under 32 blocks. 7 rows
// leave the last warp one row; 25 to 64 blocks a row give rows of both
// alignments (34 bytes a block) and full and short passes. Each row
// must be the bits of that row alone, and match the CPU to rounding.
TEST_CASE("cuda q8_0 matvec rows are the bits of each row alone",
          "[cuda][device]") {
    if (!cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    constexpr std::uint32_t rows = 7;
    for (const std::uint32_t nblk : {25u, 33u, 40u, 64u}) {
        const std::uint32_t cols = nblk * 32;
        DYNAMIC_SECTION("blocks " << nblk) {
            const auto w = quant_rows(TensorType::kQ8_0, rows, cols, nblk);
            const auto x = random_floats(cols, 3);
            const Mat m{TensorType::kQ8_0, w.data(), rows, cols};
            cuda_pool_reset();
            std::vector<float> got(rows), cpu(rows);
            matvec_cuda(m, x, got);
            matvec(m, x, cpu);
            if (cuda_q8_int8_on()) {
                // On Q8_0 activations (i#1254): the CPU's block terms,
                // float(p) * (d_w * d_x) with p the exact integer dot,
                // summed in block order. The device sums the same terms
                // in another order, so a float rounding apart.
                std::vector<float> xd(nblk);
                std::vector<std::int8_t> xq(cols);
                quantize_activation_q8_0(x, xd.data(), xq.data());
                for (std::uint32_t r = 0; r < rows; ++r) {
                    const std::byte* row =
                        w.data() + std::size_t{r} * nblk * 34;
                    float s = 0.0f;
                    for (std::uint32_t b = 0; b < nblk; ++b) {
                        std::uint16_t h;
                        std::memcpy(&h, row + b * 34, 2);
                        int p = 0;
                        for (int j = 0; j < 32; ++j) {
                            p += static_cast<int>(static_cast<std::int8_t>(
                                     row[b * 34 + 2 + j])) *
                                 xq[b * 32 + j];
                        }
                        s += static_cast<float>(p) * (f16_to_f32(h) * xd[b]);
                    }
                    cpu[r] = s;
                }
            }
            for (std::uint32_t r = 0; r < rows; ++r) {
                std::vector<float> one(1);
                matvec_cuda(mat_rows(m, r, 1), x, one);
                REQUIRE(std::bit_cast<std::uint32_t>(one[0]) ==
                        std::bit_cast<std::uint32_t>(got[r]));
                REQUIRE(got[r] ==
                        Catch::Approx(cpu[r]).epsilon(1e-4).margin(1e-4));
            }
            cuda_pool_reset();
        }
    }
}
