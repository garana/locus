#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/registry.hpp"
#include "locus/kv/kv_quant.hpp"
#include "locus/model/gqa_attend.hpp"
#include "locus/model/transformer.hpp"
#include "locus/sys/thread_name.hpp"
#include "locus/sys/thread_pool.hpp"

#include <pthread.h>

using locus::sys::ThreadPool;

TEST_CASE("parallel_for covers every index exactly once",
          "[threads]") {
    auto& pool = ThreadPool::instance();
    REQUIRE(pool.parallelism() >= 1);
    // Two rounds through the same pool to exercise job reuse.
    for (int round = 0; round < 2; ++round) {
        constexpr std::size_t n = 100;
        std::vector<std::atomic<int>> hits(n);
        pool.parallel_for(
            n, [&](std::size_t i) { hits[i].fetch_add(1); });
        for (std::size_t i = 0; i < n; ++i) {
            REQUIRE(hits[i].load() == 1);
        }
    }
}

TEST_CASE("parallel_for wakes only the workers a job needs",
          "[threads]") {
    // Jobs smaller than the pool wake n - 1 workers (the caller drains
    // too); thousands of back-to-back tiny jobs must neither lose an
    // index nor hang on a wakeup that went to a worker still busy.
    auto& pool = ThreadPool::instance();
    for (std::size_t n : {2u, 3u, 5u}) {
        for (int round = 0; round < 2000; ++round) {
            std::vector<std::atomic<int>> hits(n);
            pool.parallel_for(
                n, [&](std::size_t i) { hits[i].fetch_add(1); });
            for (std::size_t i = 0; i < n; ++i) {
                REQUIRE(hits[i].load() == 1);
            }
        }
    }
}

TEST_CASE("parallel_for rethrows a worker exception",
          "[threads]") {
    auto& pool = ThreadPool::instance();
    REQUIRE_THROWS_AS(
        pool.parallel_for(8,
                          [&](std::size_t i) {
                              if (i == 5) {
                                  throw std::runtime_error("x");
                              }
                          }),
        std::runtime_error);
    // The pool must stay usable afterwards.
    std::atomic<int> ok{0};
    pool.parallel_for(4, [&](std::size_t) { ok.fetch_add(1); });
    REQUIRE(ok.load() == 4);
}

TEST_CASE("matvec_mt is bit-identical to the plain matvec",
          "[threads]") {
    using locus::backend::Mat;
    constexpr std::uint32_t rows = 301;  // not a slice multiple
    constexpr std::uint32_t cols = 32;
    std::vector<float> w(static_cast<std::size_t>(rows) * cols);
    std::vector<float> x(cols);
    std::uint32_t s = 12345;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return (static_cast<float>(s >> 8) /
                    static_cast<float>(1u << 24) -
                0.5f);
    };
    for (auto& v : w) {
        v = rnd();
    }
    for (auto& v : x) {
        v = rnd();
    }
    Mat m;
    m.type = locus::gguf::TensorType::kF32;
    m.data = reinterpret_cast<const std::byte*>(w.data());
    m.rows = rows;
    m.cols = cols;

    const auto& op =
        locus::backend::find_backend("scalar")->ops;
    std::vector<float> ref(rows), got(rows);
    op.matvec(m, x, ref);

    for (const char* t : {"1", "2", "5"}) {
        setenv("LOCUS_THREADS", t, 1);
        std::fill(got.begin(), got.end(), 0.0f);
        locus::model::matvec_mt(op, m, x, got);
        REQUIRE(got == ref);
    }
    unsetenv("LOCUS_THREADS");
    std::fill(got.begin(), got.end(), 0.0f);
    locus::model::matvec_mt(op, m, x, got);
    REQUIRE(got == ref);
}

TEST_CASE("weights_stream: madvise readahead only for models that "
          "may not stay resident",
          "[threads]") {
    using locus::model::weights_stream;
    constexpr std::uint64_t gib = 1ull << 30;
    REQUIRE_FALSE(weights_stream(2 * gib, 36 * gib));  // 3B on 36 GB
    REQUIRE_FALSE(weights_stream(18 * gib, 36 * gib));  // exactly half
    REQUIRE(weights_stream(19 * gib, 36 * gib));
    REQUIRE(weights_stream(250 * gib, 36 * gib));  // GLM-class stream
    REQUIRE(weights_stream(1, 0));  // RAM unknown: keep the old default
}

TEST_CASE("matvec_mt_group is bit-identical to one matvec_mt per job",
          "[threads]") {
    using locus::backend::Mat;
    using locus::model::MatvecJob;
    // Q4_K (a matvec_q8k type) and F32 jobs of uneven heights sharing
    // one x, like q / k / v.
    constexpr std::uint32_t cols = 512;
    std::uint32_t s = 4242;
    auto next = [&s] {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    std::vector<std::byte> wq(static_cast<std::size_t>(300) * cols / 256 *
                              144);
    for (auto& b : wq) {
        b = static_cast<std::byte>(next() >> 24);
    }
    for (std::size_t b = 0; b < wq.size() / 144; ++b) {
        wq[b * 144 + 1] = std::byte{0x20};
        wq[b * 144 + 3] = std::byte{0x20};
    }
    std::vector<float> wf(static_cast<std::size_t>(70) * cols), x(cols);
    for (auto& v : wf) {
        v = static_cast<float>(next() >> 8) / (1u << 24) - 0.5f;
    }
    for (auto& v : x) {
        v = static_cast<float>(next() >> 8) / (1u << 24) - 0.5f;
    }
    const Mat a{locus::gguf::TensorType::kQ4_K, wq.data(), 300, cols};
    const Mat b{locus::gguf::TensorType::kF32,
                reinterpret_cast<const std::byte*>(wf.data()), 70, cols};
    const auto& op = locus::backend::find_backend("scalar")->ops;
    std::vector<float> ra(a.rows), rb(b.rows);
    locus::model::matvec_mt(op, a, x, ra);
    locus::model::matvec_mt(op, b, x, rb);
    for (const char* t : {"1", "3", "8"}) {
        setenv("LOCUS_THREADS", t, 1);
        std::vector<float> ga(a.rows), gb(b.rows);
        const MatvecJob jobs[] = {{a, x, ga}, {b, x, gb}};
        locus::model::matvec_mt_group(op, jobs);
        REQUIRE(ga == ra);
        REQUIRE(gb == rb);
    }
    unsetenv("LOCUS_THREADS");
}

TEST_CASE("gqa_attend is bit-identical across thread counts",
          "[threads]") {
    // 6 query heads over 2 KV heads (group 3), 37 positions; min_work 0
    // forces the pool path, LOCUS_THREADS 1 the inline one.
    constexpr std::uint32_t heads = 6, group = 3, hd = 20, pos = 36;
    constexpr std::uint32_t kv = heads / group * hd;
    std::uint32_t s = 99;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    std::vector<float> q(heads * hd), k((pos + 1) * kv), v((pos + 1) * kv);
    for (auto* vec : {&q, &k, &v}) {
        for (auto& x : *vec) {
            x = rnd();
        }
    }
    auto krow = [&](std::uint32_t t) { return k.data() + t * kv; };
    auto vrow = [&](std::uint32_t t) { return v.data() + t * kv; };
    auto run = [&](const char* threads) {
        setenv("LOCUS_THREADS", threads, 1);
        std::vector<float> out(heads * hd, -1.0f);
        locus::model::gqa_attend(q.data(), out.data(), heads, hd, group,
                                 pos, 0.25f, krow, vrow, /*min_work=*/0);
        return out;
    };
    const auto ref = run("1");
    for (const char* t : {"2", "4", "16"}) {
        REQUIRE(run(t) == ref);
    }
    unsetenv("LOCUS_THREADS");
    // Head 0 against a direct evaluation of its softmax-weighted sum.
    std::vector<double> sc(pos + 1);
    double mx = -1e30, sum = 0.0;
    for (std::uint32_t t = 0; t <= pos; ++t) {
        double d = 0.0;
        for (std::uint32_t i = 0; i < hd; ++i) {
            d += q[i] * krow(t)[i];
        }
        sc[t] = d * 0.25;
        mx = std::max(mx, sc[t]);
    }
    for (auto& x : sc) {
        x = std::exp(x - mx);
        sum += x;
    }
    for (std::uint32_t i = 0; i < hd; ++i) {
        double o = 0.0;
        for (std::uint32_t t = 0; t <= pos; ++t) {
            o += sc[t] / sum * vrow(t)[i];
        }
        REQUIRE(ref[i] == Catch::Approx(o).margin(1e-5));
    }
}

// i#618: gqa_attend_batch runs a block of query tokens per KV head
// (gqa_kv_block), sharing each key and value row read; every token must
// equal its own gqa_attend call bit for bit, whatever the block size the
// thread count and chunk give (a partial last block included).
TEST_CASE("gqa_attend_batch equals gqa_attend per token", "[threads]") {
    constexpr std::uint32_t heads = 8, group = 4, hd = 20;
    constexpr std::uint32_t kv = heads / group * hd;
    std::uint32_t s = 7;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    // {query tokens, positions cached before them}
    const std::pair<std::uint32_t, std::uint32_t> shapes[] = {
        {1, 0}, {1, 9}, {13, 5}, {20, 0}, {7, 31}};
    for (const auto& [n, base] : shapes) {
        const std::uint32_t total = base + n;
        std::vector<float> q(std::size_t{n} * heads * hd),
            k(std::size_t{total} * kv), v(std::size_t{total} * kv);
        for (auto* vec : {&q, &k, &v}) {
            for (auto& x : *vec) {
                x = rnd();
            }
        }
        auto krow = [&](std::uint32_t t) { return k.data() + t * kv; };
        auto vrow = [&](std::uint32_t t) { return v.data() + t * kv; };
        const std::size_t qs = std::size_t{heads} * hd;
        std::vector<float> want(q.size(), -1.0f);
        for (std::uint32_t t = 0; t < n; ++t) {
            locus::model::gqa_attend(q.data() + t * qs, want.data() + t * qs,
                                     heads, hd, group, base + t, 0.25f, krow,
                                     vrow);
        }
        for (const char* th : {"1", "2", "4", "16"}) {
            DYNAMIC_SECTION("n " << n << " base " << base << " threads "
                                 << th) {
                setenv("LOCUS_THREADS", th, 1);
                std::vector<float> got(q.size(), -1.0f);
                locus::model::gqa_attend_batch(q.data(), got.data(), qs, n,
                                               base, heads, hd, group, 0.25f,
                                               krow, vrow);
                unsetenv("LOCUS_THREADS");
                REQUIRE(got == want);
            }
        }
    }
}

// i#1494: with a horizon, every token of the batch sees positions
// 0..horizon (a bidirectional chunk); each must equal its own gqa_attend
// call at that position bit for bit, whatever the block size, on the
// default kernels and (on a CPU with FMA) the FMA ones, with and without
// a head-size tail.
TEST_CASE("gqa_attend_batch with a horizon equals gqa_attend there",
          "[threads]") {
    using locus::model::AttendIsa;
    std::uint32_t s = 5;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    struct Shape {
        std::uint32_t heads, group, hd, n, base;
    };
    for (const Shape& sh : {Shape{8, 4, 20, 13, 5}, Shape{8, 4, 64, 20, 0},
                            Shape{32, 4, 128, 37, 11}}) {
        const std::uint32_t heads = sh.heads, group = sh.group, hd = sh.hd;
        const std::uint32_t n = sh.n, base = sh.base;
        const std::uint32_t kv = heads / group * hd;
        const std::uint32_t total = base + n, horizon = total - 1;
        std::vector<float> q(std::size_t{n} * heads * hd),
            k(std::size_t{total} * kv), v(std::size_t{total} * kv);
        for (auto* vec : {&q, &k, &v}) {
            for (auto& x : *vec) x = rnd();
        }
        auto krow = [&](std::uint32_t t) { return k.data() + t * kv; };
        auto vrow = [&](std::uint32_t t) { return v.data() + t * kv; };
        const std::size_t qs = std::size_t{heads} * hd;
        // kFma runs AVX2 / FMA code on x86: only where the CPU has it.
        std::vector<AttendIsa> isas = {AttendIsa::kAuto};
        if (locus::model::attend_fma_cpu()) isas.push_back(AttendIsa::kFma);
        for (const AttendIsa isa : isas) {
            std::vector<float> want(q.size(), -1.0f);
            for (std::uint32_t t = 0; t < n; ++t) {
                locus::model::gqa_attend(q.data() + t * qs,
                                         want.data() + t * qs, heads, hd,
                                         group, horizon, 0.25f, krow, vrow,
                                         0, isa);
            }
            for (const char* th : {"1", "4", "16"}) {
                DYNAMIC_SECTION("hd " << hd << " n " << n << " isa "
                                      << static_cast<int>(isa) << " threads "
                                      << th) {
                    setenv("LOCUS_THREADS", th, 1);
                    std::vector<float> got(q.size(), -1.0f);
                    locus::model::gqa_attend_batch(
                        q.data(), got.data(), qs, n, base, heads, hd, group,
                        0.25f, krow, vrow, isa, horizon);
                    unsetenv("LOCUS_THREADS");
                    REQUIRE(got == want);
                }
            }
        }
    }
}

// i#618: on an AVX CPU the attention kernels run their 8-wide build;
// it must give the 4-wide build's bits, decode and batched, with head
// sizes that leave a tail (hd % 8 != 0) and that do not. i#1456: the
// batched build for hd % 8 == 0 scores eight queries a key row and runs
// the values in 64-position tiles, so also a group of 7 (Qwen2.5's)
// over 169 positions (three tiles, the last partial).
TEST_CASE("gqa attention AVX build gives the 4-wide bits", "[threads]") {
    if (!locus::model::attend_avx()) {
        SKIP("CPU lacks AVX (or not x86-64)");
    }
    std::uint32_t s = 11;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    struct Shape {
        std::uint32_t heads, group, hd, n, base;
    };
    for (const Shape& sh : {Shape{8, 4, 20, 13, 40}, Shape{8, 4, 64, 13, 40},
                            Shape{14, 7, 64, 19, 150}}) {
        const std::uint32_t heads = sh.heads, group = sh.group, hd = sh.hd;
        const std::uint32_t kv = heads / group * hd;
        const std::uint32_t n = sh.n, base = sh.base, total = base + n;
        std::vector<float> q(std::size_t{n} * heads * hd),
            k(std::size_t{total} * kv), v(std::size_t{total} * kv);
        for (auto* vec : {&q, &k, &v}) {
            for (auto& x : *vec) {
                x = rnd();
            }
        }
        auto krow = [&](std::uint32_t t) { return k.data() + t * kv; };
        auto vrow = [&](std::uint32_t t) { return v.data() + t * kv; };
        const std::size_t qs = std::size_t{heads} * hd;
        const auto run = [&](bool off, std::vector<float>& dec,
                             std::vector<float>& bat) {
            locus::model::attend_avx_off() = off;
            dec.assign(q.size(), -1.0f);
            bat.assign(q.size(), -1.0f);
            for (std::uint32_t t = 0; t < n; ++t) {
                locus::model::gqa_attend(q.data() + t * qs,
                                         dec.data() + t * qs, heads, hd,
                                         group, base + t, 0.25f, krow, vrow);
            }
            locus::model::gqa_attend_batch(q.data(), bat.data(), qs, n, base,
                                           heads, hd, group, 0.25f, krow,
                                           vrow);
            locus::model::attend_avx_off() = false;
        };
        std::vector<float> dec4, bat4, dec8, bat8;
        run(true, dec4, bat4);
        run(false, dec8, bat8);
        INFO("hd " << hd << " group " << group << " base " << base);
        REQUIRE(std::memcmp(dec8.data(), dec4.data(),
                            dec4.size() * sizeof(float)) == 0);
        REQUIRE(std::memcmp(bat8.data(), bat4.data(),
                            bat4.size() * sizeof(float)) == 0);
        REQUIRE(bat4 == dec4);
    }
}

// i#1311 / i#1327: the FMA build (AVX2 + FMA, or NEON) has its own
// bits, but decode and batch
// must agree on them, whatever the block, thread count, the eight-query
// groups' tails and the 64-position value tiles; and it must stay close
// to the AVX / 4-wide build.
TEST_CASE("gqa attention FMA build: decode and batch agree", "[threads]") {
    if (!locus::model::attend_fma_cpu()) {
        SKIP("no FMA build here (x86-64 without AVX2 / FMA)");
    }
    using locus::model::AttendIsa;
    constexpr std::uint32_t heads = 8, group = 4;
    std::uint32_t s = 13;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    // {head size, query tokens, positions cached before them}
    const std::uint32_t shapes[][3] = {
        {64, 13, 40}, {64, 20, 0}, {64, 9, 150}, {128, 7, 70}};
    for (const auto& [hd, n, base] : shapes) {
        const std::uint32_t kv = heads / group * hd;
        const std::uint32_t total = base + n;
        std::vector<float> q(std::size_t{n} * heads * hd),
            k(std::size_t{total} * kv), v(std::size_t{total} * kv);
        for (auto* vec : {&q, &k, &v}) {
            for (auto& x : *vec) {
                x = rnd();
            }
        }
        auto krow = [&](std::uint32_t t) { return k.data() + t * kv; };
        auto vrow = [&](std::uint32_t t) { return v.data() + t * kv; };
        const std::size_t qs = std::size_t{heads} * hd;
        const auto decode = [&](AttendIsa isa) {
            std::vector<float> out(q.size(), -1.0f);
            for (std::uint32_t t = 0; t < n; ++t) {
                locus::model::gqa_attend(
                    q.data() + t * qs, out.data() + t * qs, heads, hd, group,
                    base + t, 0.25f, krow, vrow,
                    locus::model::kAttendMinWork, isa);
            }
            return out;
        };
        const std::vector<float> dec = decode(AttendIsa::kFma);
        const std::vector<float> ref = decode(AttendIsa::kAuto);
        for (const char* th : {"1", "4"}) {
            DYNAMIC_SECTION("hd " << hd << " n " << n << " base " << base
                                  << " threads " << th) {
                setenv("LOCUS_THREADS", th, 1);
                std::vector<float> bat(q.size(), -1.0f);
                locus::model::gqa_attend_batch(q.data(), bat.data(), qs, n,
                                               base, heads, hd, group, 0.25f,
                                               krow, vrow, AttendIsa::kFma);
                unsetenv("LOCUS_THREADS");
                REQUIRE(std::memcmp(bat.data(), dec.data(),
                                    dec.size() * sizeof(float)) == 0);
                for (std::size_t i = 0; i < dec.size(); ++i) {
                    INFO("element " << i);
                    REQUIRE(dec[i] ==
                            Catch::Approx(ref[i]).epsilon(1e-4).margin(1e-5));
                }
            }
        }
    }
}

// i#1356: on the NEON FMA build the batched attention reads an f16
// cache's rows as stored, widened in registers; the widening is exact,
// so it must give the bits of the same rows widened to floats first.
TEST_CASE("gqa attention reads f16 rows as their f32 values",
          "[threads]") {
    using locus::model::AttendIsa;
    if (!locus::model::attend_f16_rows(AttendIsa::kFma, 64)) {
        SKIP("no f16 rows here (not the NEON FMA build)");
    }
    constexpr std::uint32_t heads = 8, group = 4;
    std::uint32_t s = 17;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    // {head size, query tokens, positions cached before them}
    const std::uint32_t shapes[][3] = {{64, 13, 40}, {64, 9, 150},
                                       {128, 7, 70}};
    for (const auto& [hd, n, base] : shapes) {
        const std::uint32_t kv = heads / group * hd;
        const std::uint32_t total = base + n;
        std::vector<float> q(std::size_t{n} * heads * hd),
            k(std::size_t{total} * kv), v(std::size_t{total} * kv);
        for (auto* vec : {&q, &k, &v}) {
            for (auto& x : *vec) {
                x = rnd();
            }
        }
        // The halves, and the floats they hold.
        std::vector<std::uint16_t> k16(k.size()), v16(v.size());
        locus::kv::kv_quantize_row(k.data(), k.size(), k16.data(),
                                   locus::kv::KvType::kF16);
        locus::kv::kv_quantize_row(v.data(), v.size(), v16.data(),
                                   locus::kv::KvType::kF16);
        locus::kv::kv_dequantize_row(k16.data(), k.size(), k.data(),
                                     locus::kv::KvType::kF16);
        locus::kv::kv_dequantize_row(v16.data(), v.size(), v.data(),
                                     locus::kv::KvType::kF16);
        const std::size_t qs = std::size_t{heads} * hd;
        for (const char* th : {"1", "4"}) {
            DYNAMIC_SECTION("hd " << hd << " n " << n << " base " << base
                                  << " threads " << th) {
                setenv("LOCUS_THREADS", th, 1);
                std::vector<float> want(q.size(), -1.0f),
                    got(q.size(), -1.0f);
                locus::model::gqa_attend_batch(
                    q.data(), want.data(), qs, n, base, heads, hd, group,
                    0.25f,
                    [&](std::uint32_t t) { return k.data() + t * kv; },
                    [&](std::uint32_t t) { return v.data() + t * kv; },
                    AttendIsa::kFma);
                locus::model::gqa_attend_batch(
                    q.data(), got.data(), qs, n, base, heads, hd, group,
                    0.25f,
                    [&](std::uint32_t t) {
                        return static_cast<const std::uint16_t*>(
                            k16.data() + t * kv);
                    },
                    [&](std::uint32_t t) {
                        return static_cast<const std::uint16_t*>(
                            v16.data() + t * kv);
                    },
                    AttendIsa::kFma);
                unsetenv("LOCUS_THREADS");
                REQUIRE(std::memcmp(got.data(), want.data(),
                                    want.size() * sizeof(float)) == 0);
            }
        }
    }
}

// i#1368: on the NEON FMA build the attention reads a q8 / q4 cache's
// rows as stored, decoding 4 elements at a time with the codec's one
// multiply, so it must give the bits of the same rows decoded first.
TEST_CASE("gqa attention reads q8 / q4 rows as their decoded values",
          "[threads]") {
    using locus::kv::KvType;
    using locus::model::AttendIsa;
    if (!locus::model::attend_f16_rows(AttendIsa::kFma, 64)) {
        SKIP("no stored rows here (not the NEON FMA build)");
    }
    constexpr std::uint32_t heads = 8, group = 4;
    std::uint32_t s = 19;
    auto rnd = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / (1u << 24) - 0.5f;
    };
    // {head size, query tokens, positions cached before them}
    const std::uint32_t shapes[][3] = {{64, 13, 40}, {64, 9, 150},
                                       {128, 7, 70}};
    for (const KvType type : {KvType::kQ8, KvType::kQ4}) {
        for (const auto& [hd, n, base] : shapes) {
            const std::uint32_t kv = heads / group * hd;
            const std::uint32_t total = base + n;
            const std::size_t rb = locus::kv::kv_row_bytes(kv, type);
            std::vector<float> q(std::size_t{n} * heads * hd),
                k(std::size_t{total} * kv), v(std::size_t{total} * kv);
            for (auto* vec : {&q, &k, &v}) {
                for (auto& x : *vec) {
                    x = rnd();
                }
            }
            // The stored rows, and the floats they decode to.
            std::vector<std::uint8_t> kq(total * rb), vq(total * rb);
            for (std::uint32_t t = 0; t < total; ++t) {
                locus::kv::kv_quantize_row(k.data() + t * kv, kv,
                                           kq.data() + t * rb, type);
                locus::kv::kv_quantize_row(v.data() + t * kv, kv,
                                           vq.data() + t * rb, type);
                locus::kv::kv_dequantize_row(kq.data() + t * rb, kv,
                                             k.data() + t * kv, type);
                locus::kv::kv_dequantize_row(vq.data() + t * rb, kv,
                                             v.data() + t * kv, type);
            }
            const std::size_t qs = std::size_t{heads} * hd;
            DYNAMIC_SECTION((type == KvType::kQ8 ? "q8" : "q4")
                            << " hd " << hd << " n " << n << " base "
                            << base) {
                std::vector<float> want(q.size(), -1.0f),
                    got(q.size(), -1.0f);
                locus::model::gqa_attend_batch(
                    q.data(), want.data(), qs, n, base, heads, hd, group,
                    0.25f,
                    [&](std::uint32_t t) { return k.data() + t * kv; },
                    [&](std::uint32_t t) { return v.data() + t * kv; },
                    AttendIsa::kFma);
                const auto row = [&](const std::vector<std::uint8_t>& b,
                                     std::uint32_t t) {
                    return b.data() + std::size_t{t} * rb;
                };
                if (type == KvType::kQ8) {
                    locus::model::gqa_attend_batch(
                        q.data(), got.data(), qs, n, base, heads, hd,
                        group, 0.25f,
                        [&](std::uint32_t t) {
                            return locus::model::KvQ8Row{row(kq, t), 0};
                        },
                        [&](std::uint32_t t) {
                            return locus::model::KvQ8Row{row(vq, t), 0};
                        },
                        AttendIsa::kFma);
                } else {
                    locus::model::gqa_attend_batch(
                        q.data(), got.data(), qs, n, base, heads, hd,
                        group, 0.25f,
                        [&](std::uint32_t t) {
                            return locus::model::KvQ4Row{row(kq, t), 0};
                        },
                        [&](std::uint32_t t) {
                            return locus::model::KvQ4Row{row(vq, t), 0};
                        },
                        AttendIsa::kFma);
                }
                REQUIRE(std::memcmp(got.data(), want.data(),
                                    want.size() * sizeof(float)) == 0);
            }
        }
    }
}

// i#45: a Scope makes a pool of its own the calling thread's current
// one, so every loop that thread runs fans out there; it nests, and
// other threads keep the process-wide pool.
TEST_CASE("a ThreadPool::Scope reroutes the calling thread's loops",
          "[threads]") {
    ThreadPool& global = ThreadPool::instance();
    ThreadPool own(1);  // one worker besides the caller
    REQUIRE(own.parallelism() == 2);
    {
        const ThreadPool::Scope scope(own);
        REQUIRE(&ThreadPool::instance() == &own);
        std::vector<std::atomic<int>> hits(64);
        ThreadPool::instance().parallel_for(
            hits.size(), [&](std::size_t i) { hits[i].fetch_add(1); });
        for (const auto& h : hits) {
            REQUIRE(h.load() == 1);
        }
        // The pool's own worker sees it as current too, so a nested
        // loop stays here. Index 0 waits (up to 10 s) until the worker
        // has taken an index, so the worker takes part however late it
        // is scheduled (a fail, not a hang, if it never does).
        const std::thread::id caller = std::this_thread::get_id();
        std::vector<const ThreadPool*> where(64, nullptr);
        std::atomic<bool> other{false};
        ThreadPool::instance().parallel_for(where.size(), [&](std::size_t i) {
            where[i] = &ThreadPool::instance();
            if (std::this_thread::get_id() != caller) {
                other.store(true);
            }
            const auto until =
                std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (i == 0 && !other.load() &&
                   std::chrono::steady_clock::now() < until) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        });
        REQUIRE(other.load());
        for (const ThreadPool* p : where) {
            REQUIRE(p == &own);
        }
        // Another thread is not affected.
        const ThreadPool* seen = nullptr;
        std::thread([&] { seen = &ThreadPool::instance(); }).join();
        REQUIRE(seen == &global);
        {
            ThreadPool inner(0);
            const ThreadPool::Scope nested(inner);
            REQUIRE(&ThreadPool::instance() == &inner);
            REQUIRE(ThreadPool::instance().parallelism() == 1);
        }
        REQUIRE(&ThreadPool::instance() == &own);
    }
    REQUIRE(&ThreadPool::instance() == &global);
}

TEST_CASE("dot_f32_8 sums in its fixed lane order", "[threads]") {
    // Lane j takes elements j, j + 8, ...; the lanes add as a fixed
    // tree, then the tail (n = 19: two full rounds and a tail of 3).
    constexpr std::uint32_t n = 19;
    std::vector<float> a(n), b(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        a[i] = 1.0f / static_cast<float>(i + 3);
        b[i] = static_cast<float>(i % 5) - 1.75f;
    }
    float acc[8] = {};
    for (std::uint32_t i = 0; i < 16; ++i) {
        acc[i % 8] += a[i] * b[i];
    }
    float want = ((acc[0] + acc[1]) + (acc[2] + acc[3])) +
                 ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (std::uint32_t i = 16; i < n; ++i) {
        want += a[i] * b[i];
    }
    REQUIRE(locus::model::dot_f32_8(a.data(), b.data(), n) == want);
    REQUIRE(locus::model::dot_f32_8(a.data(), b.data(), 3) ==
            (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]);
}

// i#1381: a thread names itself for profilers; a name past 15
// characters is cut to 15 (Linux's limit), not refused.
TEST_CASE("set_thread_name names the calling thread", "[threads]") {
    const auto name_of = [](const char* want) {
        std::string got;
        std::thread t([&] {
            locus::sys::set_thread_name(want);
            char buf[64] = {};
            pthread_getname_np(pthread_self(), buf, sizeof(buf));
            got = buf;
        });
        t.join();
        return got;
    };
    REQUIRE(name_of("locus-test") == "locus-test");
    REQUIRE(name_of("locus-a-very-long-name") == "locus-a-very-lo");
}
