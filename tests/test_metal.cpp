// The Metal backend's skeleton (i#865): device, shared buffers, the
// kernel library compiled from source, and the registry entry.

#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <string>
#include <string_view>
#include <mutex>
#include <random>
#include <tuple>
#include <utility>
#include <span>
#include <stdexcept>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/cpu_ops.hpp"
#include "locus/backend/gpu_metrics.hpp"
#include "locus/backend/gpu_profile.hpp"
#include "locus/backend/metal/attention.hpp"
#include "locus/backend/metal/context.hpp"
#include "locus/backend/metal/conv.hpp"
#include "locus/backend/metal/matvec.hpp"
#include "locus/backend/metal/seq.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/engine/disk_prefix_key.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/dense.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/sys/mmap_file.hpp"
#include "locus/tok/tokenizer.hpp"
#include "qwen_tiny.hpp"

using locus::backend::metal::Context;

namespace {

template <typename T>
std::span<const std::byte> bytes_of(const T& v) {
    return std::as_bytes(std::span<const T>(&v, 1));
}

}  // namespace

TEST_CASE("metal is in the registry (selectable when usable)",
          "[metal]") {
    const auto* b = locus::backend::find_backend("metal");
    REQUIRE(b != nullptr);
    CHECK(b->available == Context::usable());
    CHECK(b->selectable == Context::usable());
    // Never the default: the GPU backends before it stay first.
    CHECK(locus::backend::best_backend().name != "metal");
    if (Context::usable()) {
        CHECK(&locus::backend::resolve_backend("metal") == b);
        // Stage 1 runs the math on the CPU kernels.
        CHECK(b->ops.matvec != nullptr);
        CHECK(b->ops.dequant_row != nullptr);
    } else {
        CHECK_THROWS_AS(locus::backend::resolve_backend("metal"),
                        std::invalid_argument);
    }
}

TEST_CASE("metal opens the device and compiles its kernels", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    Context& ctx = Context::get();
    CHECK(&Context::get() == &ctx);  // one per process
    CHECK_FALSE(ctx.device_name().empty());
    CHECK(ctx.has_kernel("add_f32"));
    CHECK_FALSE(ctx.has_kernel("no_such_kernel"));
}

TEST_CASE("metal buffers round-trip through shared storage", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    Context& ctx = Context::get();
    Context::Buffer z = ctx.alloc(4096);
    REQUIRE(z.data != nullptr);
    CHECK(z.bytes == 4096);
    const auto* zb = static_cast<const unsigned char*>(z.data);
    CHECK(std::all_of(zb, zb + 4096, [](unsigned char c) { return c == 0; }));
    ctx.free(z);
    CHECK(z.handle == nullptr);
    CHECK(z.data == nullptr);
    ctx.free(z);  // freeing an empty buffer is a no-op

    std::vector<std::byte> src(1000);
    for (std::size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<std::byte>(i * 7 + 3);
    }
    Context::Buffer u = ctx.upload(src);
    REQUIRE(u.bytes == src.size());
    CHECK(std::memcmp(u.data, src.data(), src.size()) == 0);
    ctx.free(u);

    Context::Buffer e = ctx.alloc(0);  // a valid, empty buffer
    CHECK(e.handle != nullptr);
    CHECK(e.bytes == 0);
    ctx.free(e);
}

TEST_CASE("metal add_f32 matches the CPU", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    Context& ctx = Context::get();
    // Not a multiple of the group: the tail threads must not write.
    constexpr std::uint32_t n = 1000;
    std::vector<float> a(n), b(n), want(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        a[i] = 0.5f * static_cast<float>(i) - 100.0f;
        b[i] = 1.0f / static_cast<float>(i + 1);
        want[i] = a[i] + b[i];
    }
    Context::Buffer ba = ctx.upload(std::as_bytes(std::span(a)));
    Context::Buffer bb = ctx.upload(std::as_bytes(std::span(b)));
    // One float past the end, which must stay untouched.
    Context::Buffer out = ctx.alloc((n + 1) * sizeof(float));
    static_cast<float*>(out.data)[n] = 42.0f;
    const Context::Arg args[] = {{&ba, 0}, {&bb, 0}, {&out, 0}};
    const std::uint32_t params = n;
    ctx.dispatch("add_f32", args, bytes_of(params), n, 64);
    const auto* got = static_cast<const float*>(out.data);
    for (std::uint32_t i = 0; i < n; ++i) {
        REQUIRE(got[i] == want[i]);
    }
    CHECK(got[n] == 42.0f);

    // A buffer offset: add the second half of a to b's first half.
    ctx.dispatch("add_f32",
                 std::vector<Context::Arg>{{&ba, (n / 2) * sizeof(float)},
                                           {&bb, 0},
                                           {&out, 0}},
                 bytes_of(n / 2), n / 2, 32);
    for (std::uint32_t i = 0; i < n / 2; ++i) {
        REQUIRE(got[i] == a[n / 2 + i] + b[i]);
    }

    CHECK_THROWS_AS(ctx.dispatch("no_such_kernel", args, bytes_of(params),
                                 n, 64),
                    std::invalid_argument);
    CHECK_THROWS_AS(ctx.dispatch("add_f32", args, bytes_of(params), n,
                                 1u << 20),
                    std::invalid_argument);
    ctx.free(ba);
    ctx.free(bb);
    ctx.free(out);
}

// i#1689: a batch commits its first N dispatches early, without
// waiting, and the rest in a second command buffer; the two run in
// order on the one queue, so each dispatch still sees the one before.
// 50 in-place adds of b into out give 50 b at any N, and the batch
// counts two submits when N < 50, one otherwise (no empty tail; N = 49
// leaves a tail of one dispatch, which must still run).
TEST_CASE("metal early commit keeps a batch's order", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    Context& ctx = Context::get();
    // Puts the shared Context's setting back even when a REQUIRE fails,
    // so later [metal] cases run with the default.
    struct Restore {
        Context& ctx;
        std::size_t saved;
        ~Restore() { ctx.set_early_commit(saved); }
    } restore{ctx, ctx.early_commit()};
    constexpr std::uint32_t n = 4096, k = 50;
    std::vector<float> b(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        b[i] = 0.25f * static_cast<float>(i % 7) + 1.0f;
    }
    Context::Buffer bb = ctx.upload(std::as_bytes(std::span(b)));
    Context::Buffer out = ctx.alloc(n * sizeof(float));
    auto& submits =
        locus::backend::gpu_metrics(locus::backend::GpuApi::kMetal).submits;
    for (const std::size_t early : {0u, 1u, 3u, 16u, 49u, 50u, 64u}) {
        INFO("early commit " << early);
        ctx.set_early_commit(early);
        std::memset(out.data, 0, n * sizeof(float));
        const Context::Arg args[] = {{&out, 0}, {&bb, 0}, {&out, 0}};
        const std::uint64_t s0 = submits.load();
        ctx.begin_batch();
        for (std::uint32_t j = 0; j < k; ++j) {
            ctx.dispatch("add_f32", args, bytes_of(n), n, 256);
        }
        ctx.end_batch();
        const std::uint64_t parts = early != 0 && early < k ? 2 : 1;
        CHECK(submits.load() - s0 == parts);
        const auto* got = static_cast<const float*>(out.data);
        for (std::uint32_t i = 0; i < n; ++i) {
            REQUIRE(got[i] == static_cast<float>(k) * b[i]);
        }
    }
    // An abandoned batch waits for its early part: out holds its 3
    // adds, not the 8 after it, never committed.
    ctx.set_early_commit(3);
    std::memset(out.data, 0, n * sizeof(float));
    const Context::Arg args[] = {{&out, 0}, {&bb, 0}, {&out, 0}};
    ctx.begin_batch();
    for (std::uint32_t j = 0; j < 11; ++j) {
        ctx.dispatch("add_f32", args, bytes_of(n), n, 256);
    }
    ctx.abandon_batch();
    const auto* got = static_cast<const float*>(out.data);
    for (std::uint32_t i = 0; i < n; ++i) {
        REQUIRE(got[i] == 3.0f * b[i]);
    }
    ctx.free(bb);
    ctx.free(out);
}

// i#1426: while gpu_profile() records, a dispatch run alone reports its
// command buffer's GPU span under its kernel's name, and a batch reports
// each dispatch's own span from its encoder's timestamps (or one
// "batch" span where the device cannot sample), under the Metal
// device's frame. The spans fall in the wall time around them (host
// time converted to the steady clock).
TEST_CASE("metal command buffers report their GPU time to the recorder",
          "[metal][gpu_profile]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    using locus::backend::GpuProfile;
    Context& ctx = Context::get();
    constexpr std::uint32_t n = 1 << 20;
    std::vector<float> a(n, 1.0f), b(n, 2.0f);
    Context::Buffer ba = ctx.upload(std::as_bytes(std::span(a)));
    Context::Buffer bb = ctx.upload(std::as_bytes(std::span(b)));
    Context::Buffer out = ctx.alloc(n * sizeof(float));
    const Context::Arg args[] = {{&ba, 0}, {&bb, 0}, {&out, 0}};
    const std::string dev = "metal " + ctx.device_name() + ";";

    // Sums the window of the 5 s up to t1 by kind: a span placed on the
    // wrong clock (Metal's host time is tens of seconds behind the
    // steady one after a sleep) falls outside and reads 0.
    struct Sums {
        std::uint64_t kernel = 0, batch = 0, busy = 0, silu = 0;
    };
    const Context::Arg silu_args[] = {{&out, 0}, {&ba, 0}};
    // batches 0: the dispatches run alone; else that many batches of
    // them, the first timed when time_first. Dispatches from silu_from
    // on run silu_mul instead of add_f32 (a second kernel to find).
    // alternate: odd batches run silu_mul throughout, a token of two
    // batches.
    const auto run = [&](int batches, bool time_first, int dispatches,
                         std::uint32_t len, int silu_from = -1,
                         bool alternate = false) {
        GpuProfile p(0);  // a second is summed as soon as it is over
        GpuProfile* const prev = locus::backend::set_gpu_profile(&p);
        const std::uint64_t t0 = locus::backend::gpu_profile_now_ns();
        for (int b = 0; b < std::max(batches, 1); ++b) {
            if (batches > 0) {
                if (b == 0 && time_first) {
                    ctx.time_next_batch();
                }
                ctx.begin_batch();
            }
            for (int i = 0; i < dispatches; ++i) {
                if ((silu_from >= 0 && i >= silu_from) ||
                    (alternate && b % 2 == 1)) {
                    ctx.dispatch("silu_mul", silu_args, bytes_of(len), len,
                                 64);
                } else {
                    ctx.dispatch("add_f32", args, bytes_of(len), len, 64);
                }
            }
            if (batches > 0) {
                ctx.end_batch();
            }
        }
        const std::uint64_t t1 = locus::backend::gpu_profile_now_ns();
        locus::backend::set_gpu_profile(prev);
        Sums s;
        for (const auto& [stack, ns] :
             p.window(t1 + 2'000'000'000, 5)) {
            INFO("stack " << stack);
            REQUIRE(stack.rfind(dev, 0) == 0);  // the device frame first
            if (stack.ends_with(";idle")) {
                continue;
            }
            s.busy += ns;
            if (stack.ends_with(";add_f32")) s.kernel += ns;
            if (stack.ends_with(";batch")) s.batch += ns;
            if (stack.ends_with(";silu_mul")) s.silu += ns;
        }
        INFO("busy " << s.busy << " ns over " << (t1 - t0) << " ns");
        CHECK(s.busy == s.kernel + s.batch + s.silu);
        CHECK(s.busy <= t1 - t0);  // inside the wall time
        CHECK(p.late_ns() == 0);
        return s;
    };
    const Sums alone = run(0, false, 4, n);
    CHECK(alone.kernel > 0);
    CHECK(alone.batch == 0);
    // A device that samples at the stage boundary must also get its
    // sample buffers (Metal refuses one over 32 KB).
    REQUIRE(ctx.times_dispatches() == ctx.samples_stage_boundary());
    const Sums timed = run(1, true, 4, n);
    if (ctx.times_dispatches()) {
        CHECK(timed.kernel > 0);  // each dispatch's own span
        CHECK(timed.batch == 0);
        // 2100 dispatches: past one sample buffer's 2048, into a second.
        // Those past 2048 run silu_mul, so only the second buffer's
        // samples (its range, the name offset) can report silu_mul.
        const Sums many = run(1, true, 2100, 4096, 2048);
        CHECK(many.kernel > 0);
        CHECK(many.silu > 0);
        CHECK(many.batch == 0);
        // 32 batches at the default 1 in 16: some timed, the rest whole.
        if (std::getenv("LOCUS_GPU_PROFILE_EVERY") == nullptr) {
            const Sums mixed = run(32, false, 4, n);
            CHECK(mixed.kernel > 0);
            CHECK(mixed.batch > 0);
            // Batches alternating add_f32 / silu_mul, a token of 2: a
            // fixed stride of 16 would time only one parity, so only one
            // kernel; a random place in each of the 16 strides times
            // both (all 16 on one parity: 2^-15).
            const Sums alt = run(256, false, 4, 4096, -1, true);
            CHECK(alt.kernel > 0);
            CHECK(alt.silu > 0);
        }
    } else {
        CHECK(timed.batch > 0);  // the command buffer's span
    }
    ctx.free(ba);
    ctx.free(bb);
    ctx.free(out);
}

namespace {

using locus::gguf::TensorType;

// rows x cols weights of type t: random bytes, with each block's f16
// scales set to small values so the dot products stay finite.
std::vector<std::byte> random_weights(TensorType t, std::uint32_t rows,
                                      std::uint32_t cols, std::uint32_t seed) {
    std::mt19937 rng(seed);
    if (t == TensorType::kF32) {
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        std::vector<float> f(static_cast<std::size_t>(rows) * cols);
        for (auto& v : f) {
            v = d(rng);
        }
        std::vector<std::byte> b(f.size() * sizeof(float));
        std::memcpy(b.data(), f.data(), b.size());
        return b;
    }
    struct Blk {
        std::uint32_t elems, bytes, d_off;
        int dmin_off;
    };
    if (t == TensorType::kBF16) {
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        std::vector<std::byte> b(static_cast<std::size_t>(rows) * cols * 2);
        for (std::size_t i = 0; i < b.size(); i += 2) {
            const float f = d(rng);
            std::uint32_t u;
            std::memcpy(&u, &f, 4);
            const auto h = static_cast<std::uint16_t>(u >> 16);
            std::memcpy(b.data() + i, &h, 2);
        }
        return b;
    }
    if (t == TensorType::kF16) {
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        std::vector<std::byte> b(static_cast<std::size_t>(rows) * cols * 2);
        for (std::size_t i = 0; i < b.size(); i += 2) {
            const std::uint16_t h = locus::backend::f32_to_f16(d(rng));
            std::memcpy(b.data() + i, &h, 2);
        }
        return b;
    }
    const Blk k = t == TensorType::kQ8_0   ? Blk{32, 34, 0, -1}
                  : t == TensorType::kQ4_0 ? Blk{32, 18, 0, -1}
                  : t == TensorType::kQ5_0 ? Blk{32, 22, 0, -1}
                  : t == TensorType::kQ4_K ? Blk{256, 144, 0, 2}
                  : t == TensorType::kQ5_K ? Blk{256, 176, 0, 2}
                                           : Blk{256, 210, 208, -1};
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<std::byte> w(static_cast<std::size_t>(rows) *
                             (cols / k.elems) * k.bytes);
    for (auto& b : w) {
        b = static_cast<std::byte>(byte(rng));
    }
    const std::uint16_t d = locus::backend::f32_to_f16(0.01f);
    const std::uint16_t dmin = locus::backend::f32_to_f16(0.005f);
    for (std::size_t at = 0; at < w.size(); at += k.bytes) {
        std::memcpy(w.data() + at + k.d_off, &d, 2);
        if (k.dmin_off >= 0) {
            std::memcpy(w.data() + at + k.dmin_off, &dmin, 2);
        }
    }
    return w;
}

}  // namespace

TEST_CASE("metal matvec matches the CPU for each weight type",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const TensorType t :
         {TensorType::kF32, TensorType::kF16, TensorType::kBF16,
          TensorType::kQ8_0, TensorType::kQ4_0, TensorType::kQ5_0,
          TensorType::kQ4_K, TensorType::kQ5_K, TensorType::kQ6_K}) {
        CHECK(mb::matvec_supported(t));
        // Rows not a multiple of the 8 a threadgroup takes; one shape
        // with fewer blocks per row than the 16 lanes.
        for (const auto& [rows, cols] :
             {std::pair<std::uint32_t, std::uint32_t>{37, 512},
              {1027, 3072}, {5, 256}}) {
            CAPTURE(static_cast<int>(t), rows, cols);
            const auto w = random_weights(t, rows, cols, rows + cols);
            const locus::backend::Mat m{t, w.data(), rows, cols};
            std::vector<float> x(cols), want(rows), got(rows);
            for (auto& v : x) {
                v = dist(rng);
            }
            locus::backend::matvec(m, x, want);
            mb::matvec(m, x, got);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(got[r] ==
                        Catch::Approx(want[r]).margin(1e-3).epsilon(1e-4));
            }
            // The cached weight serves a second call with new inputs.
            for (auto& v : x) {
                v = dist(rng);
            }
            locus::backend::matvec(m, x, want);
            mb::matvec(m, x, got);
            REQUIRE(got[rows - 1] ==
                    Catch::Approx(want[rows - 1]).margin(1e-3).epsilon(1e-4));
            // The repeat hook gives the same result.
            std::vector<float> rep(rows);
            CHECK(mb::matvec_repeat(m, x, rep, 3) > 0.0);
            CHECK(rep == got);
        }
    }
    CHECK_FALSE(mb::matvec_supported(TensorType::kQ2_K));
    std::vector<float> x(4), out(4);
    const std::vector<std::byte> none(64);
    const locus::backend::Mat bad{TensorType::kF32, none.data(), 4, 4};
    std::vector<float> shortx(3);
    CHECK_THROWS_AS(mb::matvec(bad, shortx, out), std::invalid_argument);
    CHECK_THROWS_AS(mb::matvec_repeat(bad, x, out, 0), std::invalid_argument);
    mb::drop_weights();
}

TEST_CASE("metal forward tracks the CPU on llama in each weight mix",
          "[metal][e2e]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    // Llama 3.2 1B in Q4_K_M (Q4_K and Q6_K), Q8_0, and two made from
    // the Q8_0 with llama-quantize --allow-requantize (i#907): Q4_0
    // (with a Q6_K head) and Q5_K_M (Q5_K and Q6_K); requantized, so
    // only fit for this GPU-against-CPU check, not for quality numbers.
    // Qwen2.5 0.5B Q8_0 is qwen2's attention (q / k / v biases, NEOX
    // RoPE); Qwen1.5-MoE-A2.7B adds routed and gated shared experts;
    // Qwen3-Coder-30B-A3B is qwen3moe (per-head q / k norm, 128 experts);
    // Qwen3Guard-Gen-0.6B is dense qwen3 (the same attention, q wider
    // than n_embd: 16 * 128 against 1024).
    int ran = 0;
    for (const char* name :
         {"llama-3.2-1b-q4_k_m.gguf", "llama-3.2-1b-q8_0.gguf",
          "llama-3.2-1b-q4_0.gguf", "llama-3.2-1b-q5_k_m.gguf",
          "qwen2.5-0.5b-instruct-q8_0.gguf",
          "Qwen1.5-MoE-A2.7B.Q4_K_M.gguf",
          "qwen3-coder-30b-a3b-instruct-q4_k_m.gguf",
          "Qwen3Guard-Gen-0.6B.Q8_0.gguf"}) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + name;
        if (!std::filesystem::exists(path)) {
            WARN(path << " absent: skipped");  // the others still run
            continue;
        }
        CAPTURE(name);
        ++ran;
        auto g = locus::gguf::GgufFile::open(path);
        auto model = locus::model::TransformerModel::load(g);
        // The CPU reference with f32 activations, as the GPU computes
        // (its Q8_K default rounds them, which moves the logits ~2%).
        model.use_q8k_activations(false);
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        const std::uint32_t nv = model.hparams().n_vocab;
        // The same tokens through the best CPU backend and Metal: the
        // prompt, then the CPU's greedy continuation.
        std::vector<locus::tok::TokenId> ids =
            tok->encode("The capital of France is", true);
        const auto run = [&](std::string_view be) {
            model.use_backend(*locus::backend::find_backend(be));
            auto cache = model.make_cache();
            auto ws = model.make_workspace();
            locus::kv::PagedKvCache::Seq seq;
            std::vector<float> logits(nv);
            std::vector<std::vector<float>> all;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(ids[i], cache, seq, ws, logits);
                all.push_back(logits);
            }
            cache.release(seq);
            return all;
        };
        {
            // Extend ids with 12 greedy CPU tokens.
            model.use_backend(locus::backend::best_backend());
            auto cache = model.make_cache();
            auto ws = model.make_workspace();
            locus::kv::PagedKvCache::Seq seq;
            std::vector<float> logits(nv);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(ids[i], cache, seq, ws, logits);
            }
            for (int i = 0; i < 12; ++i) {
                ids.push_back(locus::model::argmax(logits));
                REQUIRE(cache.ensure_capacity(seq, 1));
                model.forward(ids.back(), cache, seq, ws, logits);
            }
            cache.release(seq);
        }
        const auto cpu = run(locus::backend::best_backend().name);
        const std::uint64_t before =
            locus::model::TransformerModel::metal_forward_tokens();
        // The one-kernel attention (the default at this length), then
        // the three passes.
        for (const bool three : {false, true}) {
            CAPTURE(three);
            if (three) {
                setenv("LOCUS_METAL_ATTN_PASSES", "3", 1);
            }
            const auto gpu = run("metal");
            unsetenv("LOCUS_METAL_ATTN_PASSES");
            // Every token took the GPU path.
            CHECK(locus::model::TransformerModel::metal_forward_tokens() -
                      before ==
                  ids.size() * (three ? 2 : 1));
            for (std::size_t t = 0; t < ids.size(); ++t) {
                CAPTURE(t);
                CHECK(locus::model::argmax(gpu[t]) ==
                      locus::model::argmax(cpu[t]));
                float worst = 0.0f, scale = 0.0f;
                for (std::uint32_t r = 0; r < nv; ++r) {
                    worst = std::max(worst, std::abs(gpu[t][r] - cpu[t][r]));
                    scale = std::max(scale, std::abs(cpu[t][r]));
                }
                CHECK(worst <= 0.01f * scale);
            }
        }
    }
    if (ran == 0) {
        SKIP("none of the llama test models is present");
    }
}

TEST_CASE("metal matmuls match the CPU matvec per token",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // Both prefill tiles on every Mac (i#1074: the default is the GPU
    // family's), the caller's LOCUS_METAL_MM_TILE put back after.
    struct EnvGuard {
        std::string old;
        bool had = false;
        EnvGuard() {
            if (const char* e = std::getenv("LOCUS_METAL_MM_TILE")) {
                old = e;
                had = true;
            }
        }
        ~EnvGuard() {
            if (had) {
                ::setenv("LOCUS_METAL_MM_TILE", old.c_str(), 1);
            } else {
                ::unsetenv("LOCUS_METAL_MM_TILE");
            }
        }
    } guard;
    const char* tile = GENERATE("64", "128");
    ::setenv("LOCUS_METAL_MM_TILE", tile, 1);
    CAPTURE(tile);
    // Rows and tokens off both tiles (64 or 128 x 32), strided rows.
    for (const TensorType ty :
         {TensorType::kQ4_K, TensorType::kQ6_K, TensorType::kQ8_0,
          TensorType::kQ4_0, TensorType::kQ5_0, TensorType::kF32,
          TensorType::kF16, TensorType::kBF16}) {
        CAPTURE(static_cast<int>(ty));
        for (const auto& [rows, cols, n_tok] :
             {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>{
                  200, 512, 37},
              {64, 256, 1}, {1027, 3072, 70}}) {
            CAPTURE(rows, cols, n_tok);
            const auto w = random_weights(ty, rows, cols, rows);
            const locus::backend::Mat m{ty, w.data(), rows, cols};
            const std::uint32_t xs = cols + 8, os = rows + 4;
            std::vector<float> x(std::size_t{n_tok} * xs);
            for (auto& v : x) {
                v = dist(rng);
            }
            std::vector<float> init(std::size_t{n_tok} * os);
            for (auto& v : init) {
                v = dist(rng);
            }
            Context::Buffer wb = ctx.upload(w);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            for (const bool acc : {false, true}) {
                CAPTURE(acc);
                Context::Buffer ob = ctx.upload(std::as_bytes(std::span(init)));
                {
                    std::lock_guard lk(mb::device_mutex());
                    REQUIRE(mb::record_matmul(ctx, ty, rows, cols, n_tok, wb,
                                              0, xb, 0, xs, ob, 0, os, acc));
                }
                const auto* got = static_cast<const float*>(ob.data);
                std::vector<float> want(rows);
                for (std::uint32_t t = 0; t < n_tok; ++t) {
                    locus::backend::matvec(
                        m, {x.data() + std::size_t{t} * xs, cols}, want);
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        const float base =
                            acc ? init[std::size_t{t} * os + r] : 0.0f;
                        REQUIRE(got[std::size_t{t} * os + r] ==
                                Catch::Approx(base + want[r])
                                    .margin(1e-3)
                                    .epsilon(1e-4));
                    }
                    // Past the rows, the stride's padding is untouched.
                    for (std::uint32_t r = rows; r < os; ++r) {
                        REQUIRE(got[std::size_t{t} * os + r] ==
                                init[std::size_t{t} * os + r]);
                    }
                }
                ctx.free(ob);
            }
            ctx.free(wb);
            ctx.free(xb);
        }
    }
    // Types without a matmul kernel say so and record nothing.
    Context::Buffer none = ctx.alloc(64);
    std::lock_guard lk(mb::device_mutex());
    CHECK_FALSE(mb::record_matmul(ctx, TensorType::kQ5_K, 4, 256, 2, none, 0,
                                  none, 0, 256, none, 0, 4, false));
    ctx.free(none);
}

/** @returns Whether the default prefill matmul stages type t's A and B
 *  in half (i#1379): then its outputs are held to 4e-3 of their RMS. */
bool half_staged(TensorType t) {
    return t == TensorType::kQ8_0 || t == TensorType::kQ4_K ||
           t == TensorType::kQ6_K || t == TensorType::kQ4_0 ||
           t == TensorType::kQ5_0;
}

// i#1379: the default prefill matmuls (LOCUS_METAL_MM_TILE unset) of
// the half-staged types, against the CPU matvec per token: rows and
// tokens off the 64 x 32 tile, strided rows, plain and accumulated. Half
// staging rounds each activation and weight to 11 bits, so each output
// is held to 4e-3 of the RMS of its token's outputs (about 2e-3 seen),
// not to the float tiles' 1e-4.
TEST_CASE("metal half-staged matmuls track the CPU matvec", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct EnvGuard {
        std::string old;
        bool had = false;
        EnvGuard() {
            if (const char* e = std::getenv("LOCUS_METAL_MM_TILE")) {
                old = e;
                had = true;
                ::unsetenv("LOCUS_METAL_MM_TILE");
            }
        }
        ~EnvGuard() {
            if (had) {
                ::setenv("LOCUS_METAL_MM_TILE", old.c_str(), 1);
            }
        }
    } guard;
    const TensorType ty =
        GENERATE(TensorType::kQ8_0, TensorType::kQ4_K, TensorType::kQ6_K,
                 TensorType::kQ4_0, TensorType::kQ5_0);
    CAPTURE(static_cast<int>(ty));
    for (const auto& [rows, cols, n_tok] :
         {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>{200, 512,
                                                                  37},
          {64, 256, 1}, {1027, 3072, 70}, {128, 2048, 64}}) {
        CAPTURE(rows, cols, n_tok);
        const auto w = random_weights(ty, rows, cols, rows);
        const locus::backend::Mat m{ty, w.data(), rows, cols};
        const std::uint32_t xs = cols + 8, os = rows + 4;
        std::vector<float> x(std::size_t{n_tok} * xs);
        for (auto& v : x) {
            v = dist(rng);
        }
        std::vector<float> init(std::size_t{n_tok} * os);
        for (auto& v : init) {
            v = dist(rng);
        }
        Context::Buffer wb = ctx.upload(w);
        Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
        for (const bool acc : {false, true}) {
            CAPTURE(acc);
            Context::Buffer ob = ctx.upload(std::as_bytes(std::span(init)));
            {
                std::lock_guard lk(mb::device_mutex());
                REQUIRE(mb::record_matmul(ctx, ty, rows, cols, n_tok, wb, 0,
                                          xb, 0, xs, ob, 0, os, acc));
            }
            const auto* got = static_cast<const float*>(ob.data);
            std::vector<float> want(rows);
            double worst = 0.0;
            for (std::uint32_t t = 0; t < n_tok; ++t) {
                locus::backend::matvec(
                    m, {x.data() + std::size_t{t} * xs, cols}, want);
                double ss = 0.0;
                for (const float v : want) {
                    ss += double(v) * v;
                }
                const double rms = std::sqrt(ss / rows);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    const float base =
                        acc ? init[std::size_t{t} * os + r] : 0.0f;
                    const double err = std::abs(
                        double(got[std::size_t{t} * os + r]) -
                        (double(base) + want[r]));
                    worst = std::max(worst, err / rms);
                }
                // Past the rows, the stride's padding is untouched.
                for (std::uint32_t r = rows; r < os; ++r) {
                    REQUIRE(got[std::size_t{t} * os + r] ==
                            init[std::size_t{t} * os + r]);
                }
            }
            CAPTURE(worst);
            CHECK(worst <= 4e-3);
            ctx.free(ob);
        }
        ctx.free(wb);
        ctx.free(xb);
    }
}

// i#1191: the 8-token-wide matmul against the CPU matvec per column,
// at 1 to 13 columns (tails of the 8-wide tile), rows off the 64-row
// tile, strided columns, plain and accumulated.
TEST_CASE("metal 8-wide matmul matches the CPU matvec per column",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    std::mt19937 rng(1191);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const TensorType ty :
         {TensorType::kQ4_K, TensorType::kQ6_K, TensorType::kQ8_0}) {
        CAPTURE(static_cast<int>(ty));
        for (const auto& [rows, cols, n] :
             {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>{
                  200, 512, 3},
              {64, 256, 1}, {1027, 3072, 8}, {130, 256, 13}}) {
            CAPTURE(rows, cols, n);
            const auto w = random_weights(ty, rows, cols, rows);
            const locus::backend::Mat m{ty, w.data(), rows, cols};
            const std::uint32_t xs = cols + 8, os = rows + 4;
            std::vector<float> x(std::size_t{n} * xs), init(std::size_t{n} * os);
            for (auto& v : x) v = dist(rng);
            for (auto& v : init) v = dist(rng);
            Context::Buffer wb = ctx.upload(w);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            for (const bool acc : {false, true}) {
                CAPTURE(acc);
                Context::Buffer ob = ctx.upload(std::as_bytes(std::span(init)));
                {
                    std::lock_guard lk(mb::device_mutex());
                    REQUIRE(mb::record_matmul8(ctx, ty, rows, cols, n, wb, 0,
                                               xb, 0, xs, ob, 0, os, acc));
                }
                const auto* got = static_cast<const float*>(ob.data);
                std::vector<float> want(rows);
                for (std::uint32_t t = 0; t < n; ++t) {
                    locus::backend::matvec(
                        m, {x.data() + std::size_t{t} * xs, cols}, want);
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        const float base =
                            acc ? init[std::size_t{t} * os + r] : 0.0f;
                        REQUIRE(got[std::size_t{t} * os + r] ==
                                Catch::Approx(base + want[r])
                                    .margin(1e-3)
                                    .epsilon(1e-4));
                    }
                    for (std::uint32_t r = rows; r < os; ++r) {
                        REQUIRE(got[std::size_t{t} * os + r] ==
                                init[std::size_t{t} * os + r]);
                    }
                }
                ctx.free(ob);
            }
            ctx.free(wb);
            ctx.free(xb);
        }
    }
    Context::Buffer none = ctx.alloc(64);
    std::lock_guard lk(mb::device_mutex());
    CHECK_FALSE(mb::record_matmul8(ctx, TensorType::kQ5_K, 4, 256, 2, none,
                                   0, none, 0, 256, none, 0, 4, false));
    ctx.free(none);
}

// i#1191: µs per dispatch group for N activation columns, the 8-wide
// matmul against N matvecs, at the issue's shapes. Hidden: a benchmark.
TEST_CASE("bench: metal 8-wide matmul against N matvecs",
          "[.bench][metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    constexpr int kReps = 200;
    for (const auto& [ty, rows, cols] :
         {std::tuple<TensorType, std::uint32_t, std::uint32_t>{
              TensorType::kQ4_K, 2048, 2048},
          {TensorType::kQ4_K, 8192, 2048},
          {TensorType::kQ6_K, 8192, 2048}}) {
        const auto w = random_weights(ty, rows, cols, 7);
        Context::Buffer wb = ctx.upload(w);
        std::vector<float> x(std::size_t{8} * cols, 0.5f);
        Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
        Context::Buffer ob = ctx.alloc(std::size_t{8} * rows * 4);
        for (const std::uint32_t n : {1u, 2u, 4u, 8u}) {
            double us[2];
            for (const bool narrow : {false, true}) {
                std::lock_guard lk(mb::device_mutex());
                const auto t0 = std::chrono::steady_clock::now();
                ctx.begin_batch();
                for (int i = 0; i < kReps; ++i) {
                    if (narrow) {
                        REQUIRE(mb::record_matmul8(ctx, ty, rows, cols, n, wb,
                                                   0, xb, 0, cols, ob, 0,
                                                   rows, false));
                    } else {
                        for (std::uint32_t c = 0; c < n; ++c) {
                            mb::record_matvec(ctx, ty, rows, cols, wb, 0, xb,
                                              c * cols, ob,
                                              std::uint64_t{c} * rows, false);
                        }
                    }
                }
                ctx.end_batch();
                us[narrow ? 1 : 0] =
                    std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0)
                        .count() /
                    kReps;
            }
            WARN(locus::gguf::tensor_type_name(ty)
                 << " " << rows << "x" << cols << " n=" << n
                 << ": matvecs " << us[0] << " us, 8-wide " << us[1]
                 << " us");
        }
        ctx.free(wb);
        ctx.free(xb);
        ctx.free(ob);
    }
}

TEST_CASE("metal grouped matmul matches a matvec a slot", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    std::mt19937 rng(29);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // 23 tokens of 3 picks over 6 experts, expert 0 taking most slots
    // (past one 32-slot tile), expert 5 none.
    const std::uint32_t n_expert = 6, k = 3, n_tok = 23, slots = n_tok * k;
    std::vector<std::uint32_t> route(slots);
    std::uniform_int_distribution<std::uint32_t> pick(0, 9);
    for (auto& e : route) {
        const std::uint32_t r = pick(rng);
        e = r < 5 ? 0 : r - 5;  // 0 .. 4
    }
    for (const TensorType ty :
         {TensorType::kQ4_K, TensorType::kQ6_K, TensorType::kQ8_0,
          TensorType::kQ5_0}) {
        CAPTURE(static_cast<int>(ty));
        const std::uint32_t rows = 100, cols = 512;
        const auto w = random_weights(ty, rows * n_expert, cols, 7);
        const std::uint64_t eb = mb::matvec_weight_bytes(ty, rows, cols);
        // Gate-like (x row s / k) and down-like (x row s) inputs.
        for (const std::uint32_t div : {k, 1u}) {
            CAPTURE(div);
            const std::uint32_t xs = cols + 8, os = rows + 4;
            std::vector<float> x(std::size_t{slots} * xs);
            for (auto& v : x) {
                v = dist(rng);
            }
            std::vector<float> init(std::size_t{slots} * os, 7.0f);
            Context::Buffer wb = ctx.upload(w);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            Context::Buffer ob = ctx.upload(std::as_bytes(std::span(init)));
            Context::Buffer rb = ctx.upload(std::as_bytes(std::span(route)));
            Context::Buffer ib = ctx.alloc(
                (slots + 3 * std::size_t{mb::moe_max_tiles(slots, n_expert)}) *
                4);
            {
                std::lock_guard lk(mb::device_mutex());
                mb::record_moe_tiles(ctx, rb, slots, n_expert, ib);
                REQUIRE(mb::record_matmul_id(ctx, ty, rows, cols, slots,
                                             n_expert, wb, 0, eb, xb, xs, div,
                                             ob, os, ib));
            }
            const auto* got = static_cast<const float*>(ob.data);
            std::vector<float> want(rows);
            for (std::uint32_t s = 0; s < slots; ++s) {
                const locus::backend::Mat m{
                    ty, w.data() + route[s] * eb, rows, cols};
                locus::backend::matvec(
                    m, {x.data() + std::size_t{s / div} * xs, cols}, want);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    REQUIRE(got[std::size_t{s} * os + r] ==
                            Catch::Approx(want[r]).margin(1e-3).epsilon(1e-4));
                }
                // The stride's padding is untouched.
                REQUIRE(got[std::size_t{s} * os + rows] == 7.0f);
            }
            for (auto* b : {&wb, &xb, &ob, &rb, &ib}) {
                ctx.free(*b);
            }
        }
    }
}

TEST_CASE("metal batched prefill tracks the CPU", "[metal][e2e]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    int ran = 0;
    // Llama Q4_K_M and Q8_0, qwen2's attention (biases, NEOX RoPE),
    // MoE: routed and gated shared experts (Qwen1.5-MoE), qwen3moe, and
    // dense qwen3 (Qwen3Guard-Gen: q / k norms, q wider than n_embd).
    for (const char* name :
         {"llama-3.2-1b-q4_k_m.gguf", "llama-3.2-1b-q8_0.gguf",
          "qwen2.5-0.5b-instruct-q8_0.gguf", "Qwen1.5-MoE-A2.7B.Q4_K_M.gguf",
          "qwen3-coder-30b-a3b-instruct-q4_k_m.gguf",
          "Qwen3Guard-Gen-0.6B.Q8_0.gguf"}) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + name;
        if (!std::filesystem::exists(path)) {
            WARN(path << " absent: skipped");
            continue;
        }
        ++ran;
        CAPTURE(name);
        auto g = locus::gguf::GgufFile::open(path);
        auto model = locus::model::TransformerModel::load(g);
        model.use_q8k_activations(false);  // the f32 CPU reference
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        const std::uint32_t nv = model.hparams().n_vocab;
        // Past two 256-token sub-chunks, so the all-logits run takes
        // three (a one-row run takes the whole prompt), and the next
        // token's decode takes the split attention (past 512).
        std::string text;
        for (int i = 0; i < 60; ++i) {
            text += "The quick brown fox jumps over the lazy dog. ";
        }
        const auto ids = tok->encode(text, true);
        REQUIRE(ids.size() > 512);
        const auto prefill = [&](std::string_view be, bool all) {
            model.use_backend(*locus::backend::find_backend(be));
            auto cache = model.make_cache();
            auto ws = model.make_workspace();
            locus::kv::PagedKvCache::Seq seq;
            REQUIRE(cache.ensure_capacity(
                seq, static_cast<std::uint32_t>(ids.size()) + 1));
            std::vector<float> logits((all ? ids.size() : 1) * nv);
            model.forward_batch(ids, cache, seq, ws, logits, all);
            REQUIRE(seq.n_tokens == ids.size());
            // One more token on top, to check the KV the prefill wrote.
            std::vector<float> next(nv);
            model.forward(locus::model::argmax(std::span<const float>(
                              logits.data() + logits.size() - nv, nv)),
                          cache, seq, ws, next);
            cache.release(seq);
            return std::pair(logits, next);
        };
        const auto close = [&](std::span<const float> a,
                               std::span<const float> b) {
            CHECK(locus::model::argmax(a) == locus::model::argmax(b));
            float worst = 0.0f, scale = 0.0f;
            for (std::size_t r = 0; r < a.size(); ++r) {
                worst = std::max(worst, std::abs(a[r] - b[r]));
                scale = std::max(scale, std::abs(b[r]));
            }
            // 3% of the logits' scale: the half-staged matmuls (i#1379)
            // put Qwen3-Coder 30B's within 1.4% (M4 Max); 1% before.
            CHECK(worst <= 0.03f * scale);
        };
        const auto cpu = prefill(locus::backend::best_backend().name,
                                 false);
        // The tiled causal attention (the default), then attn_rows.
        for (const bool tiled : {true, false}) {
            CAPTURE(tiled);
            if (!tiled) {
                setenv("LOCUS_METAL_ATTN_TILED", "0", 1);
            }
            const std::uint64_t before =
                locus::model::TransformerModel::metal_forward_tokens();
            const auto gpu = prefill("metal", false);
            // The prompt and the next token all ran on the GPU.
            CHECK(locus::model::TransformerModel::metal_forward_tokens() -
                      before ==
                  ids.size() + 1);
            close(gpu.first, cpu.first);
            close(gpu.second, cpu.second);
            // All logits: a row each, the last as the one-row run's.
            const auto all = prefill("metal", true);
            unsetenv("LOCUS_METAL_ATTN_TILED");
            REQUIRE(all.first.size() == ids.size() * nv);
            close(std::span<const float>(all.first).subspan(
                      (ids.size() - 1) * nv, nv),
                  cpu.first);
        }
        {
            // The tiled prefill attention, not the simdgroup-matrix one.
            setenv("LOCUS_METAL_ATTN_MMA", "0", 1);
            const auto tiled = prefill("metal", false);
            unsetenv("LOCUS_METAL_ATTN_MMA");
            close(tiled.first, cpu.first);
            close(tiled.second, cpu.second);
            // The decode's one-kernel attention, not split-K.
            setenv("LOCUS_METAL_ATTN_SPLIT", "0", 1);
            const auto whole = prefill("metal", false);
            unsetenv("LOCUS_METAL_ATTN_SPLIT");
            close(whole.second, cpu.second);
        }
        if (model.hparams().n_expert > 0) {
            // The experts as a matvec slot each, not grouped matmuls.
            setenv("LOCUS_METAL_MOE_MM", "0", 1);
            const auto slots = prefill("metal", false);
            unsetenv("LOCUS_METAL_MOE_MM");
            close(slots.first, cpu.first);
            close(slots.second, cpu.second);
        }
    }
    if (ran == 0) {
        SKIP("none of the llama test models is present");
    }
}

TEST_CASE("metal tiled and simdgroup-matrix attention match attn_rows",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    // The parameter blocks of kernels.metal.
    struct AttnParams {
        std::uint64_t block_floats, layer_off, v_off;
        std::uint32_t n_pos, block_tokens, n_heads, n_kv_heads, head_dim;
        float kq_scale;
    };
    struct AttnRowsParams {
        AttnParams a;
        std::uint32_t base, q_stride;
    };
    Context& ctx = Context::get();
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // Head widths 32 (64-position chunks before the cap), 64 and 128;
    // queries off the 8- and 64-query tiles (and past one 64-query
    // block); a base so chunks span blocks.
    for (const auto& [hd, m] :
         {std::pair<std::uint32_t, std::uint32_t>{32, 21}, {64, 21},
          {128, 21}, {64, 70}, {128, 70}}) {
        CAPTURE(hd, m);
        const std::uint32_t H = 4, KV = 2, bt = 16, base = 37;
        const std::uint32_t n_pos = base + m;
        const std::uint32_t n_blocks = (n_pos + bt - 1) / bt;
        const std::size_t kvd = std::size_t{KV} * hd;
        const std::size_t layer = 2 * bt * kvd;  // one layer: K then V
        // Blocks in reverse order, so the block table matters.
        std::vector<std::uint32_t> blocks(n_blocks);
        for (std::uint32_t b = 0; b < n_blocks; ++b) {
            blocks[b] = n_blocks - 1 - b;
        }
        std::vector<float> pool(std::size_t{n_blocks} * layer);
        for (auto& v : pool) {
            v = dist(rng);
        }
        const std::uint32_t qs = H * hd;
        std::vector<float> q(std::size_t{m} * qs);
        for (auto& v : q) {
            v = dist(rng);
        }
        Context::Buffer pb = ctx.upload(std::as_bytes(std::span(pool)));
        Context::Buffer bb = ctx.upload(std::as_bytes(std::span(blocks)));
        Context::Buffer qb = ctx.upload(std::as_bytes(std::span(q)));
        Context::Buffer o1 = ctx.alloc(q.size() * 4);
        Context::Buffer o2 = ctx.alloc(q.size() * 4);
        Context::Buffer o3 = ctx.alloc(q.size() * 4);
        const AttnRowsParams p{{layer, 0, bt * kvd, m, bt, H, KV, hd,
                                1.0f / std::sqrt(float(hd))},
                               base,
                               qs};
        const auto params = std::as_bytes(std::span(&p, 1));
        const Context::Arg a1[] = {{&qb, 0}, {&pb, 0}, {&bb, 0}, {&o1, 0}};
        const Context::Arg a2[] = {{&qb, 0}, {&pb, 0}, {&bb, 0}, {&o2, 0}};
        ctx.dispatch("attn_rows", a1, params, m * H * 256, 256);
        ctx.dispatch("attn_rows_tiled", a2, params, ((m + 7) / 8) * H * 256,
                     256);
        const Context::Arg a3[] = {{&qb, 0}, {&pb, 0}, {&bb, 0}, {&o3, 0}};
        // 64 queries of a head a threadgroup (8 simdgroups).
        ctx.dispatch("attn_rows_mma", a3, params, ((m + 63) / 64) * H * 256,
                     256);
        const auto* r = static_cast<const float*>(o1.data);
        const auto* t = static_cast<const float*>(o2.data);
        const auto* u = static_cast<const float*>(o3.data);
        for (std::size_t i = 0; i < q.size(); ++i) {
            REQUIRE(t[i] == Catch::Approx(r[i]).margin(1e-5).epsilon(1e-4));
            REQUIRE(u[i] == Catch::Approx(r[i]).margin(1e-5).epsilon(1e-4));
        }
        for (auto* b : {&pb, &bb, &qb, &o1, &o2, &o3}) {
            ctx.free(*b);
        }
    }
}

// i#1335, i#1336: attn_fa_h<hd> and attn_fa_h<hd>_f16 (the prefill
// attention at heads 64 and 128) against attn_rows over the same halves
// as floats. Their Q is rounded to half, so they match within a
// tolerance, not exactly. The page slots past the sequence hold NaN, as
// a reused page might: no output may see them.
TEST_CASE("metal flash-attention prefill matches attn_rows", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    struct AttnParams {
        std::uint64_t block_floats, layer_off, v_off;
        std::uint32_t n_pos, block_tokens, n_heads, n_kv_heads, head_dim;
        float kq_scale;
    };
    struct AttnRowsParams {
        AttnParams a;
        std::uint32_t base, q_stride;
    };
    Context& ctx = Context::get();
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // Heads 64 and 128 with: queries off the 8-query block, a base off
    // the 64-position step, past one step and several; a lone query.
    struct Case {
        std::uint32_t hd, m, base;
    };
    std::vector<Case> cases;
    for (const std::uint32_t hd : {64u, 128u}) {
        for (const auto& [m, base] :
             {std::pair<std::uint32_t, std::uint32_t>{21, 37}, {70, 0},
              {70, 150}, {1, 300}, {8, 64}}) {
            cases.push_back({hd, m, base});
        }
    }
    for (const auto& [hd, m, base] : cases) {
        CAPTURE(hd, m, base);
        const std::uint32_t H = 4, KV = 2, bt = 16;
        const std::uint32_t n_pos = base + m;
        const std::uint32_t n_blocks = (n_pos + bt - 1) / bt;
        const std::size_t kvd = std::size_t{KV} * hd;
        const std::size_t layer = 2 * bt * kvd;  // one layer: K then V
        // Blocks in reverse order, so the block table matters.
        std::vector<std::uint32_t> blocks(n_blocks);
        for (std::uint32_t b = 0; b < n_blocks; ++b) {
            blocks[b] = n_blocks - 1 - b;
        }
        std::vector<std::uint16_t> pool16(std::size_t{n_blocks} * layer);
        std::vector<float> pool(pool16.size());
        for (std::size_t i = 0; i < pool.size(); ++i) {
            pool16[i] = locus::backend::f32_to_f16(dist(rng));
            pool[i] = locus::backend::f16_to_f32(pool16[i]);
        }
        // NaN in the last page's slots past the sequence, K and V.
        for (std::uint32_t t = n_pos; t < n_blocks * bt; ++t) {
            const std::size_t row =
                std::size_t{blocks[t / bt]} * layer + (t % bt) * kvd;
            for (std::size_t i = 0; i < kvd; ++i) {
                for (const std::size_t at : {row + i, row + bt * kvd + i}) {
                    pool[at] = std::numeric_limits<float>::quiet_NaN();
                    pool16[at] = 0x7e00;  // an f16 NaN
                }
            }
        }
        const std::uint32_t qs = H * hd;
        std::vector<float> q(std::size_t{m} * qs);
        for (auto& v : q) {
            v = dist(rng);
        }
        Context::Buffer pb = ctx.upload(std::as_bytes(std::span(pool)));
        Context::Buffer ph = ctx.upload(std::as_bytes(std::span(pool16)));
        Context::Buffer bb = ctx.upload(std::as_bytes(std::span(blocks)));
        Context::Buffer qb = ctx.upload(std::as_bytes(std::span(q)));
        Context::Buffer o1 = ctx.alloc(q.size() * 4);
        Context::Buffer o2 = ctx.alloc(q.size() * 4);
        Context::Buffer o3 = ctx.alloc(q.size() * 4);
        const AttnRowsParams p{{layer, 0, bt * kvd, m, bt, H, KV, hd,
                                1.0f / std::sqrt(float(hd))},
                               base,
                               qs};
        const auto params = std::as_bytes(std::span(&p, 1));
        const Context::Arg a1[] = {{&qb, 0}, {&pb, 0}, {&bb, 0}, {&o1, 0}};
        const Context::Arg a2[] = {{&qb, 0}, {&ph, 0}, {&bb, 0}, {&o2, 0}};
        const Context::Arg a3[] = {{&qb, 0}, {&pb, 0}, {&bb, 0}, {&o3, 0}};
        const std::string fa = "attn_fa_h" + std::to_string(hd);
        ctx.dispatch("attn_rows", a1, params, m * H * 256, 256);
        ctx.dispatch(fa + "_f16", a2, params, ((m + 7) / 8) * H * 128, 128);
        ctx.dispatch(fa, a3, params, ((m + 7) / 8) * H * 128, 128);
        const auto* r = static_cast<const float*>(o1.data);
        for (const Context::Buffer* o : {&o2, &o3}) {
            const auto* f = static_cast<const float*>(o->data);
            float worst = 0.0f;
            bool finite = true;
            for (std::size_t i = 0; i < q.size(); ++i) {
                finite = finite && std::isfinite(f[i]);
                worst = std::max(worst, std::abs(f[i] - r[i]));
            }
            CAPTURE(o == &o2 ? "f16" : "f32", worst);
            CHECK(finite);
            CHECK(worst <= 2.5e-4f);  // seen: up to 6e-5 (M4 Max)
        }
        for (auto* b : {&pb, &ph, &bb, &qb, &o1, &o2, &o3}) {
            ctx.free(*b);
        }
    }
}

TEST_CASE("metal matvec_batch matches the CPU batch (row-major)",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    std::mt19937 rng(29);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // Types with a matmul, and Q4_0 / Q5_K, which take a matvec a token.
    for (const TensorType t :
         {TensorType::kF32, TensorType::kF16, TensorType::kBF16,
          TensorType::kQ8_0, TensorType::kQ4_K, TensorType::kQ6_K,
          TensorType::kQ4_0, TensorType::kQ5_K}) {
        CAPTURE(static_cast<int>(t));
        const std::uint32_t rows = 97, cols = 512, n = 45;
        const auto w = random_weights(t, rows, cols, 7);
        const locus::backend::Mat m{t, w.data(), rows, cols};
        std::vector<float> x(std::size_t{n} * cols);
        std::vector<float> want(std::size_t{n} * rows), got(want.size());
        for (auto& v : x) {
            v = dist(rng);
        }
        locus::backend::matvec_batch_scalar(m, x, want, n);
        mb::matvec_batch(m, x, got, n);
        // The half-staged types (i#1379): within 4e-3 of the outputs'
        // RMS, as their own test holds.
        double ss = 0.0;
        for (const float v : want) {
            ss += double(v) * v;
        }
        const double tol = 4e-3 * std::sqrt(ss / double(want.size()));
        for (std::size_t i = 0; i < want.size(); ++i) {
            if (half_staged(t)) {
                REQUIRE(std::abs(double(got[i]) - want[i]) <= tol);
            } else {
                REQUIRE(got[i] ==
                        Catch::Approx(want[i]).margin(1e-3).epsilon(1e-4));
            }
        }
    }
    const auto& ops = mb::image_ops();
    CHECK(ops.matvec_batch == &mb::matvec_batch);
    CHECK(ops.self_parallel);
    CHECK_FALSE(ops.mt_safe);
    mb::drop_weights();
}

TEST_CASE("metal matvec re-uploads a new matrix at a reused address",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    // One buffer holding a matrix, then another of the same type and
    // shape (a temporary reused, a model mapped where one was): the
    // second matvec must see the new bytes.
    const std::uint32_t rows = 64, cols = 512;
    auto w = random_weights(TensorType::kQ8_0, rows, cols, 1);
    const locus::backend::Mat m{TensorType::kQ8_0, w.data(), rows, cols};
    std::vector<float> x(cols, 0.5f), got(rows), want(rows);
    mb::matvec(m, x, got);
    const auto w2 = random_weights(TensorType::kQ8_0, rows, cols, 2);
    std::copy(w2.begin(), w2.end(), w.begin());
    locus::backend::matvec(m, x, want);
    mb::matvec(m, x, got);
    for (std::uint32_t r = 0; r < rows; ++r) {
        REQUIRE(got[r] == Catch::Approx(want[r]).margin(1e-3).epsilon(1e-4));
    }
    mb::drop_weights();
}

TEST_CASE("metal forward on a GGUF parsed from memory copies its weights",
          "[metal][e2e]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/qwen2.5-0.5b-instruct-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP(path + " absent");
    }
    // A heap image, not the file's mapping: the Metal weights cannot be
    // no-copy wraps of it (page rounding would reach past the
    // allocation), so they are copies; the forward still runs on the
    // GPU and tracks the CPU.
    std::ifstream f(path, std::ios::binary);
    std::vector<std::byte> image(std::filesystem::file_size(path));
    f.read(reinterpret_cast<char*>(image.data()),
           static_cast<std::streamsize>(image.size()));
    REQUIRE(f.good());
    auto g = locus::gguf::GgufFile::parse(image);
    REQUIRE_FALSE(g.file_backed());
    auto model = locus::model::TransformerModel::load(g);
    model.use_q8k_activations(false);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const std::uint32_t nv = model.hparams().n_vocab;
    const auto ids = tok->encode("The capital of France is", true);
    const auto last = [&](std::string_view be) {
        model.use_backend(*locus::backend::find_backend(be));
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(nv);
        for (const auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
        }
        cache.release(seq);
        return logits;
    };
    const auto cpu = last(locus::backend::best_backend().name);
    const std::uint64_t before =
        locus::model::TransformerModel::metal_forward_tokens();
    const auto gpu = last("metal");
    CHECK(locus::model::TransformerModel::metal_forward_tokens() - before ==
          ids.size());
    CHECK(locus::model::argmax(gpu) == locus::model::argmax(cpu));
    float worst = 0.0f, scale = 0.0f;
    for (std::uint32_t r = 0; r < nv; ++r) {
        worst = std::max(worst, std::abs(gpu[r] - cpu[r]));
        scale = std::max(scale, std::abs(cpu[r]));
    }
    CHECK(worst <= 0.01f * scale);
}

// i#1056: dense::attention on the Metal image ops runs seq_attn_mma on
// the GPU; it tracks the CPU's at the head widths the image models use,
// declines one the kernel does not take, and the image ops take it.
TEST_CASE("metal dense attention tracks the CPU", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    struct Shape {
        std::uint32_t nq, nk, heads, hd;
    };
    const Shape shapes[] = {
        {70, 50, 3, 64}, {7, 300, 2, 32}, {129, 64, 4, 128}, {1, 1, 1, 72}};
    std::mt19937 rng(1056);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto& cpu = locus::backend::best_backend().ops;
    for (const Shape& s : shapes) {
        CAPTURE(s.nq, s.nk, s.heads, s.hd);
        const std::size_t w = std::size_t{s.heads} * s.hd;
        std::vector<float> q(s.nq * w), k(s.nk * w), v(s.nk * w);
        for (auto* x : {&q, &k, &v}) {
            for (auto& f : *x) f = dist(rng);
        }
        std::vector<float> want(q.size()), got(q.size()), via(q.size());
        locus::image::dense::attention(cpu, q, s.nq, k, v, s.nk, s.heads,
                                       s.hd, want);
        REQUIRE(locus::backend::metal::attention(q, s.nq, k, v, s.nk,
                                                 s.heads, s.hd, got));
        locus::image::dense::attention(locus::backend::metal::image_ops(), q,
                                       s.nq, k, v, s.nk, s.heads, s.hd, via);
        float worst = 0.0f;
        for (std::size_t i = 0; i < want.size(); ++i) {
            worst = std::max(worst, std::abs(got[i] - want[i]));
        }
        CHECK(worst < 1e-4f);
        CHECK(via == got);  // the image ops took the GPU path
    }
    // A head width the kernel does not take: false, the CPU runs it.
    std::vector<float> q(12), k(12), v(12), out(12);
    CHECK_FALSE(locus::backend::metal::attention(q, 1, k, v, 1, 1, 12, out));
    CHECK_THROWS_AS(
        locus::backend::metal::attention(q, 2, k, v, 1, 1, 8, out),
        std::invalid_argument);
}

// i#1056: dense::attention's time on the CPU and on the Metal image ops,
// the best of 3, at a vision tower's window (Qwen2.5-VL: 16 heads of 80,
// 1024 patches) and a video DiT's token count (4096). Hidden: a
// benchmark.
TEST_CASE("bench: metal dense attention", "[.bench][metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const auto& cpu = locus::backend::best_backend().ops;
    const auto& gpu = locus::backend::metal::image_ops();
    for (const std::uint32_t n : {1024u, 4096u}) {
        const std::uint32_t heads = 16, hd = 80;
        std::vector<float> q(std::size_t{n} * heads * hd), out(q.size());
        std::mt19937 rng(1056);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& f : q) f = dist(rng);
        for (const auto* ops : {&cpu, &gpu}) {
            locus::image::dense::attention(*ops, q, n, q, q, n, heads, hd,
                                           out);  // warm-up
            double best = 1e30;
            for (int r = 0; r < 3; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                locus::image::dense::attention(*ops, q, n, q, q, n, heads, hd,
                                               out);
                best = std::min(best, std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() -
                                          t0)
                                          .count());
            }
            WARN(n << " tokens, " << (ops == &cpu ? "cpu " : "metal ")
                   << best << " ms");
        }
    }
}

// i#1050: the Metal conv2d (implicit GEMM) against the CPU's, on the
// image decoders' shapes: channel and pixel tails, strides 1 and 2,
// pads 0 and 1, 1 x 1 and 3 x 3 kernels, with and without a bias.
TEST_CASE("metal conv2d matches the CPU reference", "[metal][conv2d]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    struct Shape {
        std::uint32_t ic, oc, h, w, k, stride, pad;
        bool bias;
    };
    const Shape shapes[] = {
        {3, 70, 17, 23, 3, 1, 1, true},    {16, 128, 32, 32, 3, 1, 1, true},
        {128, 64, 20, 20, 1, 1, 0, true},  {64, 96, 31, 29, 3, 2, 1, false},
        {64, 64, 16, 16, 3, 2, 0, true},   {512, 8, 9, 7, 3, 1, 1, true},
    };
    std::mt19937 rng(1050);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const Shape& s : shapes) {
        CAPTURE(s.ic, s.oc, s.h, s.w, s.k, s.stride, s.pad);
        std::vector<float> in(std::size_t{s.ic} * s.h * s.w);
        std::vector<float> wt(std::size_t{s.oc} * s.ic * s.k * s.k);
        std::vector<float> b(s.bias ? s.oc : 0);
        for (auto* v : {&in, &wt, &b}) {
            for (auto& x : *v) {
                x = dist(rng);
            }
        }
        const std::uint32_t oh = (s.h + 2 * s.pad - s.k) / s.stride + 1;
        const std::uint32_t ow = (s.w + 2 * s.pad - s.k) / s.stride + 1;
        std::vector<float> want(std::size_t{s.oc} * oh * ow), got(want.size());
        locus::backend::conv2d_mt(in, s.ic, s.h, s.w, wt, s.oc, s.k, s.k, b,
                                  s.stride, s.pad, 1, want);
        REQUIRE(locus::backend::metal::conv2d(in, s.ic, s.h, s.w, wt, s.oc,
                                              s.k, s.k, b, s.stride, s.pad, 1,
                                              got));
        float worst = 0.0f, scale = 0.0f;
        for (std::size_t i = 0; i < want.size(); ++i) {
            worst = std::max(worst, std::abs(got[i] - want[i]));
            scale = std::max(scale, std::abs(want[i]));
        }
        CHECK(worst <= 1e-5f * scale + 1e-5f);
    }
    // Groups other than 1 stay on the CPU.
    std::vector<float> in(2 * 4 * 4), wt(2 * 1 * 3 * 3), out(2 * 4 * 4);
    CHECK_FALSE(locus::backend::metal::conv2d(in, 2, 4, 4, wt, 2, 3, 3, {},
                                              1, 1, 2, out));
}

// i#1050: a 3 x 3 conv of 128 to 128 channels on a 512 x 512 plane (a
// VAE decoder's last stage at 512 px), Metal against Vulkan.
TEST_CASE("bench: metal conv2d at a VAE shape", "[.bench][metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::uint32_t c = 128, h = 512, w = 512, k = 3;
    std::vector<float> in(std::size_t{c} * h * w), out(in.size());
    std::vector<float> wt(std::size_t{c} * c * k * k), b(c);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto* v : {&in, &wt, &b}) {
        for (auto& x : *v) {
            x = dist(rng);
        }
    }
    const auto time = [&](const auto& run) {
        run();  // warm
        double best = 1e30;
        for (int i = 0; i < 3; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            run();
            const std::chrono::duration<double, std::milli> dt =
                std::chrono::steady_clock::now() - t0;
            best = std::min(best, dt.count());
        }
        return best;
    };
    const double mt = time([&] {
        locus::backend::metal::conv2d(in, c, h, w, wt, c, k, k, b, 1, 1, 1,
                                      out);
    });
    std::printf("conv2d %u -> %u, %u x %u: metal %.1f ms", c, c, h, w, mt);
    if (locus::backend::vulkan_backend_usable()) {
        const double vk = time([&] {
            locus::backend::conv2d_vulkan(in, c, h, w, wt, c, k, k, b, 1, 1,
                                          1, out);
        });
        std::printf(", vulkan %.1f ms", vk);
    }
    std::printf("\n");
}

namespace {

/** A temp file of n random floats, removed with the object. */
struct TempFloats {
    std::string path;
    explicit TempFloats(std::size_t n) {
        path = (std::filesystem::temp_directory_path() /
                ("locus-metal-unmap-" + std::to_string(::getpid()) +
                 ".bin"))
                   .string();
        std::vector<float> v(n);
        std::mt19937 rng(29);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (auto& x : v) {
            x = d(rng);
        }
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(v.data()),
                   static_cast<std::streamsize>(v.size() * sizeof(float)));
    }
    ~TempFloats() { std::filesystem::remove(path); }
};

}  // namespace

// i#1029: unmapping a model file drops the Metal cache entries of its
// weights (whichever model held them), so a process that loads model
// after model keeps only the live ones on the device. A mapped weight
// is wrapped, not copied: the cache holds no second copy of a model.
TEST_CASE("unmapping a file releases its Metal cached weights", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    const std::uint32_t rows = 64, cols = 256;
    const TempFloats f(std::size_t{rows} * cols);
    const std::size_t base = mb::cached_weight_bytes();
    const std::size_t wraps = mb::wrapped_weight_count();
    {
        const locus::sys::MappedFile map(f.path);
        const locus::backend::Mat w{TensorType::kF32, map.bytes().data(),
                                    rows, cols};
        std::vector<float> x(cols, 0.5f), out(rows), want(rows);
        mb::matvec(w, x, out);
        locus::backend::matvec(w, x, want);
        CHECK(mb::cached_weight_bytes() == base);
        CHECK(mb::wrapped_weight_count() == wraps + 1);
        for (std::uint32_t r = 0; r < rows; ++r) {
            CHECK(out[r] == Catch::Approx(want[r]).epsilon(1e-5));
        }
        // matvec_batch (the image ops' path) reads the same wrap.
        std::vector<float> xb(std::size_t{3} * cols, 0.25f);
        std::vector<float> ob(std::size_t{3} * rows), wb(ob.size());
        mb::matvec_batch(w, xb, ob, 3);
        locus::backend::matvec_batch_scalar(w, xb, wb, 3);
        for (std::size_t i = 0; i < ob.size(); ++i) {
            CHECK(ob[i] == Catch::Approx(wb[i]).epsilon(1e-5));
        }
        CHECK(mb::wrapped_weight_count() == wraps + 1);
    }
    CHECK(mb::wrapped_weight_count() == wraps);
    CHECK(mb::cached_weight_bytes() == base);
}

// A weight in heap memory (a test's, a merged LoRA's) is copied: its
// page rounding could reach past the allocation.
TEST_CASE("a heap weight is copied into the Metal weight cache",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    const std::uint32_t rows = 32, cols = 128;
    std::vector<float> wt(std::size_t{rows} * cols, 0.125f);
    const locus::backend::Mat w{
        TensorType::kF32, reinterpret_cast<const std::byte*>(wt.data()), rows,
        cols};
    mb::drop_weights();
    std::vector<float> x(cols, 1.0f), out(rows);
    mb::matvec(w, x, out);
    CHECK(mb::wrapped_weight_count() == 0);
    CHECK(mb::cached_weight_bytes() == std::size_t{rows} * cols * 4);
    CHECK(out[0] == Catch::Approx(16.0f));
    mb::drop_weights();
}

// i#1705: the conv, attention and matvec scratch only grow; the trim
// frees each buffer over its threshold, and the ops still give the same
// result after it (they grow the buffer again).
TEST_CASE("metal trim_scratch frees the large scratch buffers",
          "[metal][conv2d]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    // 32 channels of 128 x 128: input and output 2 MB each.
    constexpr std::uint32_t c = 32, h = 128, w = 128, k = 3;
    std::vector<float> in(std::size_t{c} * h * w), wt(std::size_t{c} * c * k * k);
    std::mt19937 rng(1705);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto* v : {&in, &wt}) {
        for (auto& x : *v) x = dist(rng);
    }
    std::vector<float> first(in.size()), again(in.size());
    REQUIRE(mb::conv2d(in, c, h, w, wt, c, k, k, {}, 1, 1, 1, first));
    constexpr std::size_t kKeep = std::size_t{1} << 20;
    REQUIRE(mb::scratch_bytes() >= 2 * in.size() * 4);
    mb::trim_scratch(kKeep);
    // Every buffer left holds at most 1 MB: the conv's 5, the
    // attention's 4 and the matvec's 2.
    CHECK(mb::scratch_bytes() <= 11 * kKeep);
    CHECK(mb::scratch_bytes() < 2 * in.size() * 4);
    REQUIRE(mb::conv2d(in, c, h, w, wt, c, k, k, {}, 1, 1, 1, again));
    CHECK(again == first);
}

// The unmap hook cleans only a cache that exists: in a process that
// never ran Metal, unmapping a file makes no Metal context (meaningful
// run alone; in the whole suite an earlier test may have made it).
TEST_CASE("unmapping a file makes no Metal context", "[metal]") {
    const bool made = Context::made();
    INFO("made before: " << made);
    {
        const TempFloats f(1024);
        const locus::sys::MappedFile map(f.path);
        (void)map;
    }
    CHECK(Context::made() == made);
}

TEST_CASE("metal::Seq ops match CPU references", "[metal]") {
    if (!locus::backend::metal::Seq::available()) {
        SKIP("no Metal device");
    }
    using Seq = locus::backend::metal::Seq;
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto rnd = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) {
            x = dist(rng);
        }
        return v;
    };
    const auto near = [](float a, float b) {
        return a == Catch::Approx(b).margin(1e-4).epsilon(1e-4);
    };
    // Rows with an offset and a stride past their width.
    const std::uint32_t n = 45, d = 256, off = 8, st = d + 12;
    const std::size_t slot_n = off + std::size_t{n} * st;
    const std::vector<float> x = rnd(slot_n), y = rnd(slot_n);
    Seq q;
    for (Seq::Slot s = 0; s < 6; ++s) {
        q.reserve(s, slot_n);
    }
    const Seq::Rows xr{0, off, st}, yr{1, off, st}, orr{2, off, st};
    const auto at = [&](std::uint32_t t, std::uint32_t i) {
        return off + std::size_t{t} * st + i;
    };
    std::vector<float> got(slot_n);

    SECTION("linear (Q8_0 matmul, Q5_K matvec rows) with a bias") {
        for (const TensorType ty : {TensorType::kQ8_0, TensorType::kQ5_K}) {
            CAPTURE(static_cast<int>(ty));
            const std::uint32_t rows = 200;
            const auto wv = random_weights(ty, rows, d, 5);
            const locus::backend::Mat w{ty, wv.data(), rows, d};
            const auto b = rnd(rows);
            q.write(0, 0, x);
            q.linear(w, b, xr, Seq::Rows{2, 4, rows + 4}, n);
            q.read(2, 0, got);
            std::vector<float> want(rows);
            for (std::uint32_t t = 0; t < n; ++t) {
                locus::backend::matvec(w, {x.data() + at(t, 0), d}, want);
                // The half-staged types (i#1379): within 4e-3 of the
                // token's output RMS, as their own test holds.
                double ss = 0.0;
                for (const float v : want) {
                    ss += double(v) * v;
                }
                const double tol = 4e-3 * std::sqrt(ss / rows);
                for (std::uint32_t r = 0; r < rows; ++r) {
                    const float g = got[4 + std::size_t{t} * (rows + 4) + r];
                    if (half_staged(ty)) {
                        REQUIRE(std::abs(double(g) - (want[r] + b[r])) <=
                                tol);
                    } else {
                        REQUIRE(near(g, want[r] + b[r]));
                    }
                }
            }
        }
    }
    SECTION("linear_add scales onto the output") {
        const std::uint32_t rows = 64;
        const auto wv = random_weights(TensorType::kQ8_0, rows, d, 6);
        const locus::backend::Mat w{TensorType::kQ8_0, wv.data(), rows, d};
        q.write(0, 0, x);
        q.write(2, 0, y);
        q.linear_add(w, xr, orr, n, 0.5f);
        q.read(2, 0, got);
        std::vector<float> want(rows);
        for (std::uint32_t t = 0; t < n; ++t) {
            locus::backend::matvec(w, {x.data() + at(t, 0), d}, want);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(near(got[at(t, r)], y[at(t, r)] + 0.5f * want[r]));
            }
        }
    }
    SECTION("linear_add on a LoRA rank below 32") {
        // B is (rows x rank), read from packed rank-wide rows, as FLUX's
        // LoRA parts do.
        const std::uint32_t rows = 72;
        for (const TensorType ty :
             {TensorType::kF32, TensorType::kF16, TensorType::kBF16}) {
            for (const std::uint32_t rank : {2u, 4u, 16u}) {
                CAPTURE(static_cast<int>(ty), rank);
                const auto wv = random_weights(ty, rows, rank, rank + 7);
                const locus::backend::Mat w{ty, wv.data(), rows, rank};
                q.write(0, 0, x);
                q.write(2, 0, y);
                q.linear_add(w, {0, off, rank}, orr, n, 0.75f);
                q.read(2, 0, got);
                std::vector<float> want(rows);
                for (std::uint32_t t = 0; t < n; ++t) {
                    locus::backend::matvec(
                        w, {x.data() + off + std::size_t{t} * rank, rank},
                        want);
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        REQUIRE(near(got[at(t, r)],
                                     y[at(t, r)] + 0.75f * want[r]));
                    }
                }
            }
        }
    }
    SECTION("ln_mod and layer_norm") {
        const auto mod = rnd(2 * d);
        const auto w = rnd(d), b = rnd(d);
        q.write(0, 0, x);
        q.write(3, 0, mod);
        for (const bool affine : {false, true}) {
            CAPTURE(affine);
            if (affine) {
                q.layer_norm(xr, orr, n, d, w, b, 1e-6f);
            } else {
                q.ln_mod(xr, orr, n, d, 3, 0, d, 1e-6f);
            }
            q.read(2, 0, got);
            for (std::uint32_t t = 0; t < n; ++t) {
                double mean = 0, var = 0;
                for (std::uint32_t i = 0; i < d; ++i) {
                    mean += x[at(t, i)];
                }
                mean /= d;
                for (std::uint32_t i = 0; i < d; ++i) {
                    var += (x[at(t, i)] - mean) * (x[at(t, i)] - mean);
                }
                const double inv = 1.0 / std::sqrt(var / d + 1e-6);
                for (std::uint32_t i = 0; i < d; ++i) {
                    const double ln = (x[at(t, i)] - mean) * inv;
                    const double want = affine ? ln * w[i] + b[i]
                                               : ln * (1 + mod[d + i]) + mod[i];
                    REQUIRE(near(got[at(t, i)], static_cast<float>(want)));
                }
            }
        }
        // rms_norm (i#1556): x / rms(x) * m[d + i] + m[i].
        q.rms_norm(xr, orr, n, d, 3, 0, d, 1e-6f);
        q.read(2, 0, got);
        for (std::uint32_t t = 0; t < n; ++t) {
            double ss = 0;
            for (std::uint32_t i = 0; i < d; ++i) {
                ss += x[at(t, i)] * x[at(t, i)];
            }
            const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
            for (std::uint32_t i = 0; i < d; ++i) {
                const double want = x[at(t, i)] * inv * mod[d + i] + mod[i];
                REQUIRE(near(got[at(t, i)], static_cast<float>(want)));
            }
        }
    }
    SECTION("head_norm_rope") {
        const std::uint32_t heads = 4, hd = 64;  // 4 x 64 = d
        const auto norm = rnd(hd);
        const std::uint32_t row0 = 3;
        const auto cs = rnd(std::size_t{row0 + n} * hd);
        const auto sn = rnd(cs.size());
        q.reserve(4, cs.size());
        q.reserve(5, cs.size());
        q.write(0, 0, x);
        q.write(4, 0, cs);
        q.write(5, 0, sn);
        q.head_norm_rope(xr, n, heads, hd, norm, 4, 5, row0, 1e-6f);
        q.read(0, 0, got);
        for (std::uint32_t t = 0; t < n; ++t) {
            for (std::uint32_t h = 0; h < heads; ++h) {
                const std::size_t a0 = at(t, h * hd);
                double ss = 0;
                for (std::uint32_t i = 0; i < hd; ++i) {
                    ss += x[a0 + i] * x[a0 + i];
                }
                const double inv = 1.0 / std::sqrt(ss / hd + 1e-6);
                const std::size_t tab = std::size_t{row0 + t} * hd;
                for (std::uint32_t i = 0; i < hd; i += 2) {
                    const double x0 = x[a0 + i] * inv * norm[i];
                    const double x1 = x[a0 + i + 1] * inv * norm[i + 1];
                    REQUIRE(near(got[a0 + i], static_cast<float>(
                                     x0 * cs[tab + i] - x1 * sn[tab + i])));
                    REQUIRE(near(got[a0 + i + 1],
                                 static_cast<float>(x1 * cs[tab + i + 1] +
                                                    x0 * sn[tab + i + 1])));
                }
            }
        }
        // Rotate-half (i#1556): pair (i, i + hd / 2), heads of 128.
        const std::uint32_t hh = 2, hd2 = 128, h2 = hd2 / 2;
        const auto norm2 = rnd(hd2);
        const auto cs2 = rnd(std::size_t{row0 + n} * hd2);
        const auto sn2 = rnd(cs2.size());
        q.reserve(4, cs2.size());
        q.reserve(5, cs2.size());
        q.write(0, 0, x);
        q.write(4, 0, cs2);
        q.write(5, 0, sn2);
        q.head_norm_rope(xr, n, hh, hd2, norm2, 4, 5, row0, 1e-6f, true);
        q.read(0, 0, got);
        for (std::uint32_t t = 0; t < n; ++t) {
            for (std::uint32_t h = 0; h < hh; ++h) {
                const std::size_t a0 = at(t, h * hd2);
                double ss = 0;
                for (std::uint32_t i = 0; i < hd2; ++i) {
                    ss += x[a0 + i] * x[a0 + i];
                }
                const double inv = 1.0 / std::sqrt(ss / hd2 + 1e-6);
                const std::size_t tab = std::size_t{row0 + t} * hd2;
                for (std::uint32_t i = 0; i < h2; ++i) {
                    const double x0 = x[a0 + i] * inv * norm2[i];
                    const double x1 = x[a0 + i + h2] * inv * norm2[i + h2];
                    REQUIRE(near(got[a0 + i], static_cast<float>(
                                     x0 * cs2[tab + i] - x1 * sn2[tab + i])));
                    REQUIRE(near(got[a0 + i + h2],
                                 static_cast<float>(
                                     x1 * cs2[tab + i + h2] +
                                     x0 * sn2[tab + i + h2])));
                }
            }
        }
    }
    SECTION("attention and cross attention") {
        // Heads of 64 (4 = d / 64) and of 72 (3 heads, PixArt's width);
        // one of 256 (Ideogram 4.6's, the 16-position-chunk kernel,
        // i#1542), position counts off the chunk.
        for (const auto& [heads, hd, n_q, n_kv] :
             {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t,
                         std::uint32_t>{4, 64, n, n},
              {3, 72, 37, n}, {2, 128, n, 40}, {1, 256, n, n},
              {1, 256, 37, 40}}) {
            CAPTURE(heads, hd, n_q, n_kv);
            const auto kv = rnd(slot_n);
            q.write(0, 0, x);
            q.write(1, 0, y);
            q.write(3, 0, kv);
            q.cross_attention(xr, n_q, yr, Seq::Rows{3, off, st}, n_kv, orr,
                              heads, hd, 4, 5, 6);
            q.read(2, 0, got);
            const double sc = 1.0 / std::sqrt(double(hd));
            std::vector<double> s(n_kv);
            for (std::uint32_t t = 0; t < n_q; ++t) {
                for (std::uint32_t h = 0; h < heads; ++h) {
                    double mx = -1e300;
                    for (std::uint32_t j = 0; j < n_kv; ++j) {
                        double dd = 0;
                        for (std::uint32_t i = 0; i < hd; ++i) {
                            dd += x[at(t, h * hd + i)] * y[at(j, h * hd + i)];
                        }
                        s[j] = dd * sc;
                        mx = std::max(mx, s[j]);
                    }
                    double sum = 0;
                    for (auto& e : s) {
                        e = std::exp(e - mx);
                        sum += e;
                    }
                    for (std::uint32_t i = 0; i < hd; ++i) {
                        double o = 0;
                        for (std::uint32_t j = 0; j < n_kv; ++j) {
                            o += s[j] * kv[at(j, h * hd + i)];
                        }
                        REQUIRE(near(got[at(t, h * hd + i)],
                                     static_cast<float>(o / sum)));
                    }
                }
            }
        }
    }
    SECTION("gelu, add, gated_add and swiglu") {
        const auto gate = rnd(d + 5);
        q.reserve(3, gate.size());
        q.write(3, 0, gate);
        for (int op = 0; op < 5; ++op) {
            CAPTURE(op);
            q.write(0, 0, x);
            q.write(1, 0, y);
            if (op == 0) {
                q.gelu_tanh(xr, n, d);
            } else if (op == 1) {
                q.gelu_erf(xr, n, d);
            } else if (op == 2) {
                q.add(xr, yr, n, d);
            } else if (op == 3) {
                q.gated_add(xr, yr, n, d, 3, 5);
            } else {
                q.swiglu(xr, yr, n, d);
            }
            q.read(0, 0, got);
            for (std::uint32_t t = 0; t < n; ++t) {
                for (std::uint32_t i = 0; i < d; ++i) {
                    const double v = x[at(t, i)], w = y[at(t, i)];
                    const double u = 0.7978845608028654 *
                                     (v + 0.044715 * v * v * v);
                    const double want =
                        op == 0   ? 0.5 * v * (1 + std::tanh(u))
                        : op == 1 ? 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)))
                        : op == 2 ? v + w
                        : op == 3 ? v + gate[5 + i] * w
                                  : v / (1 + std::exp(-v)) * w;
                    REQUIRE(near(got[at(t, i)], static_cast<float>(want)));
                }
            }
            // The stride's padding is untouched.
            REQUIRE(got[at(0, d)] == x[at(0, d)]);
        }
    }
}

// i#1057: a Seq gives the device lock up between batches, so another
// thread's Metal call (here metal::conv2d, which takes the lock) runs
// during the Seq's life, at one of its flushes, not after it.
TEST_CASE("metal::Seq lets another thread's Metal call run at a flush",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    using Seq = locus::backend::metal::Seq;
    auto q = std::make_unique<Seq>();
    q->reserve(0, 16);
    std::vector<float> in(16, 1.0f), w(9, 1.0f), out(16);
    auto other = std::async(std::launch::async, [&] {
        return locus::backend::metal::conv2d(in, 1, 4, 4, w, 1, 3, 3, {}, 1,
                                             1, 1, out);
    });
    bool done = false;
    for (int i = 0; i < 2000 && !done; ++i) {
        q->add({0, 0, 16}, {0, 0, 16}, 1, 16);
        q->flush();
        done = other.wait_for(std::chrono::milliseconds(1)) ==
               std::future_status::ready;
    }
    // On a failure the Seq goes first, so the other call (and the
    // future's destructor, which waits for it) can finish.
    q.reset();
    REQUIRE(done);  // it ran while q was still alive
    REQUIRE(other.get());
    CHECK(out[5] == 9.0f);  // an inner pixel: the 3 x 3 sum of ones
}

// A Seq that throws mid-step drops its open batch when destroyed (no
// wait, no throw from the destructor), and the next Seq works.
TEST_CASE("metal::Seq destroyed mid-step leaves Metal usable", "[metal]") {
    if (!locus::backend::metal::Seq::available()) {
        SKIP("no Metal device");
    }
    using Seq = locus::backend::metal::Seq;
    const std::uint32_t d = 256;
    const auto wv = random_weights(TensorType::kQ5_K, 8, d, 3);
    const locus::backend::Mat w{TensorType::kQ5_K, wv.data(), 8, d};
    std::vector<float> x(2 * d, 1.0f);
    {
        Seq q;
        q.reserve(0, x.size());
        q.reserve(1, 16);
        q.write(0, 0, x);
        q.add({0, 0, d}, {0, 0, d}, 2, d);  // recorded, never run
        // The Q5_K matvec fallback refuses an x offset off 4.
        REQUIRE_THROWS_AS(q.linear(w, {}, {0, 1, d}, {1, 0, 8}, 2),
                          std::invalid_argument);
    }
    Seq q;
    q.reserve(0, x.size());
    q.write(0, 0, x);
    q.add({0, 0, d}, {0, 0, d}, 2, d);
    std::vector<float> got(x.size());
    q.read(0, 0, got);
    for (const float v : got) {
        REQUIRE(v == 2.0f);
    }
}

// i#1058: both Q6_K matvec layouts (the half-block one the M2 takes,
// the unit one the M4 takes) match the CPU, whichever this GPU picks.
TEST_CASE("metal Q6_K matvec layouts match the CPU", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    // Puts the caller's LOCUS_METAL_Q6K back, even past a failure.
    struct EnvGuard {
        std::string old;
        bool had = false;
        EnvGuard() {
            if (const char* e = std::getenv("LOCUS_METAL_Q6K")) {
                old = e;
                had = true;
            }
        }
        ~EnvGuard() {
            if (had) {
                ::setenv("LOCUS_METAL_Q6K", old.c_str(), 1);
            } else {
                ::unsetenv("LOCUS_METAL_Q6K");
            }
        }
    } guard;
    std::mt19937 rng(1058);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const char* layout : {"halves", "units"}) {
        ::setenv("LOCUS_METAL_Q6K", layout, 1);
        for (const auto& [rows, cols] :
             {std::pair{37u, 256u}, std::pair{200u, 3072u}}) {
            CAPTURE(layout, rows, cols);
            const auto wv = random_weights(TensorType::kQ6_K, rows, cols,
                                           rows + cols);
            const locus::backend::Mat w{TensorType::kQ6_K, wv.data(), rows,
                                        cols};
            std::vector<float> x(cols), want(rows), got(rows);
            for (auto& v : x) {
                v = dist(rng);
            }
            locus::backend::matvec(w, x, want);
            mb::matvec(w, x, got);
            for (std::uint32_t r = 0; r < rows; ++r) {
                REQUIRE(got[r] ==
                        Catch::Approx(want[r]).margin(1e-3).epsilon(1e-4));
            }
        }
    }
}

// i#1064: RoPE in the Q4_K q / k matvecs' store gives rope_norm's
// results to the bit: the decode logits match with the epilogue off.
TEST_CASE("metal decode RoPE epilogue matches rope_norm to the bit",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/llama-3.2-1b-q4_k_m.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b-q4_k_m.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("metal"));
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const auto ids = tok->encode("The capital of France is", true);
    const auto run = [&](const char* epilogue) {
        ::setenv("LOCUS_METAL_ROPE_EPILOGUE", epilogue, 1);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        std::vector<std::vector<float>> all;
        for (const auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
            all.push_back(logits);
        }
        cache.release(seq);
        ::unsetenv("LOCUS_METAL_ROPE_EPILOGUE");
        return all;
    };
    const auto fused = run("1");
    const auto apart = run("0");
    REQUIRE(fused.size() == apart.size());
    for (std::size_t t = 0; t < fused.size(); ++t) {
        CAPTURE(t);
        REQUIRE(fused[t] == apart[t]);
    }
}

// i#1064: qwen3's per-head q / k norm and its RoPE in one dispatch give
// the two kernels' results to the bit.
TEST_CASE("metal decode head norm with RoPE matches the two kernels",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) +
        "/tests/models/qwen3-coder-30b-a3b-instruct-q4_k_m.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("qwen3-coder-30b-a3b-instruct-q4_k_m.gguf absent");
    }
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("metal"));
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const auto ids = tok->encode("def fibonacci(n):", true);
    const auto run = [&](const char* fused) {
        ::setenv("LOCUS_METAL_NORM_ROPE", fused, 1);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        std::vector<std::vector<float>> all;
        for (const auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
            all.push_back(logits);
        }
        cache.release(seq);
        ::unsetenv("LOCUS_METAL_NORM_ROPE");
        return all;
    };
    const auto fused = run("1");
    const auto apart = run("0");
    REQUIRE(fused.size() == apart.size());
    for (std::size_t t = 0; t < fused.size(); ++t) {
        CAPTURE(t);
        REQUIRE(fused[t] == apart[t]);
    }
}

// i#1012: metal::Seq's unmasked attention at FLUX's 1024 px shape (4096
// image and 512 text tokens, 24 heads of 128), and at Ideogram 4.6's
// (4096 image and about 100 text tokens, 18 heads of 256; i#1542), each
// timed over 3 runs.
TEST_CASE("bench: metal seq attention at the FLUX 1024 px shape",
          "[.bench][metal]") {
    if (!locus::backend::metal::Seq::available()) {
        SKIP("no Metal device");
    }
    using Seq = locus::backend::metal::Seq;
    struct Shape {
        std::uint32_t n, heads, hd;
    };
    for (const Shape s : {Shape{4608, 24, 128}, Shape{4200, 18, 256}}) {
        const std::uint32_t n = s.n, heads = s.heads, hd = s.hd,
                            w = heads * hd;
        std::vector<float> v(std::size_t{n} * w);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& x : v) {
            x = dist(rng);
        }
        Seq q;
        for (Seq::Slot sl = 0; sl < 4; ++sl) {
            q.reserve(sl, v.size());
            q.write(sl, 0, v);
        }
        const Seq::Rows r0{0, 0, w}, r1{1, 0, w}, r2{2, 0, w}, r3{3, 0, w};
        q.attention(r0, r1, r2, r3, n, heads, hd, 4, 5, 6);
        q.flush();
        double best = 1e30;
        for (int i = 0; i < 3; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            q.attention(r0, r1, r2, r3, n, heads, hd, 4, 5, 6);
            q.flush();
            const std::chrono::duration<double, std::milli> dt =
                std::chrono::steady_clock::now() - t0;
            best = std::min(best, dt.count());
        }
        std::printf("seq attention %u x %u heads x %u: %.1f ms\n", n, heads,
                    hd, best);
    }
}

// i#1084: the decode norm fold (#1073's _pn matvecs) is on by default only
// on Apple family 9 (#1082), so this forces it on and off on whichever GPU
// runs the suite: the fold moves the low bits, so the logits agree within
// the Metal forward's bound and pick the same token at every step.
TEST_CASE("metal decode norm fold tracks the unfolded decode", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/llama-3.2-1b-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b-q8_0.gguf absent");
    }
    // The caller's LOCUS_METAL_NORM_FOLD comes back on every exit.
    struct EnvGuard {
        std::string old;
        bool had = false;
        EnvGuard() {
            if (const char* e = std::getenv("LOCUS_METAL_NORM_FOLD")) {
                old = e;
                had = true;
            }
        }
        ~EnvGuard() {
            if (had) {
                ::setenv("LOCUS_METAL_NORM_FOLD", old.c_str(), 1);
            } else {
                ::unsetenv("LOCUS_METAL_NORM_FOLD");
            }
        }
    } guard;
    // metal_forward's fold: with the batch-invariant mode on, forward()
    // takes metal_forward_multi, whose fold "metal decode over several
    // sequences tracks one at a time" covers.
    struct Mode {
        Mode() { locus::backend::metal::set_batch_invariant(false); }
        ~Mode() { locus::backend::metal::reset_batch_invariant(); }
    } const mode;
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("metal"));
    // Else both runs take the host path and agree without the fold.
    REQUIRE(model.metal_forward_supported());
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const auto ids = tok->encode("The capital of France is", true);
    const auto run = [&](const char* fold) {
        ::setenv("LOCUS_METAL_NORM_FOLD", fold, 1);
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        std::vector<float> logits(model.hparams().n_vocab);
        std::vector<std::vector<float>> all;
        for (const auto id : ids) {
            REQUIRE(cache.ensure_capacity(seq, 1));
            model.forward(id, cache, seq, ws, logits);
            all.push_back(logits);
        }
        cache.release(seq);
        return all;
    };
    const auto folded = run("1");
    const auto apart = run("0");
    REQUIRE(folded.size() == apart.size());
    // The fold moves the low bits, so equal logits at every step mean it
    // did not run (a host fallback, or the fold no longer engaging).
    float worst_any = 0.0f;
    for (std::size_t t = 0; t < folded.size(); ++t) {
        CAPTURE(t);
        float worst = 0.0f, scale = 0.0f;
        for (std::size_t i = 0; i < apart[t].size(); ++i) {
            worst = std::max(worst, std::abs(folded[t][i] - apart[t][i]));
            scale = std::max(scale, std::abs(apart[t][i]));
        }
        worst_any = std::max(worst_any, worst);
        CHECK(worst <= 0.01f * scale);
        // The same token where the top two logits are further apart than
        // the fold can move them (a near tie may flip by the low bits).
        auto sorted = apart[t];
        std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(),
                          std::greater<float>());
        if (sorted[0] - sorted[1] > 2.0f * worst) {
            CHECK(std::max_element(folded[t].begin(), folded[t].end()) -
                      folded[t].begin() ==
                  std::max_element(apart[t].begin(), apart[t].end()) -
                      apart[t].begin());
        }
    }
    CHECK(worst_any > 0.0f);
}

// i#1821: forward() leaves the last token's normed hidden state in ws.xb
// with the batch-invariant mode on, where a lone token takes
// metal_forward_multi, and off, where it takes metal_forward; so does
// forward_embedding's normed_out, which Janus's image head reads after
// its prompt steps. Before, the mode on left ws.xb untouched, so a Mac's
// embeddings were zero vectors and Janus's first image code read a stale
// state. The hidden span adds no change to the logits: with and without
// it they are equal to the bit.
TEST_CASE("metal forward leaves the normed hidden state in ws.xb",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("stories260K.gguf absent");
    }
    struct Mode {
        ~Mode() { locus::backend::metal::reset_batch_invariant(); }
    } const mode;
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    const auto& hp = model.hparams();
    const std::uint32_t E = hp.n_embd, n = 64;
    std::mt19937 rng(1821);
    std::uniform_int_distribution<int> td(1, static_cast<int>(hp.n_vocab) - 1);
    std::vector<locus::tok::TokenId> toks(n);
    for (auto& t : toks) {
        t = static_cast<locus::tok::TokenId>(td(rng));
    }
    // The normed hidden state after each step, one row a position:
    // ws.xb after forward(), or forward_embedding's normed_out (Janus's
    // prompt steps, which copy ws.xb).
    const auto run = [&](std::string_view be, bool embedding) {
        model.use_backend(*locus::backend::find_backend(be));
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        std::vector<float> logits(hp.n_vocab), normed(E);
        std::vector<std::vector<float>> rows;
        for (const auto t : toks) {
            std::fill(ws.xb.begin(), ws.xb.end(), 0.0f);
            if (embedding) {
                model.forward_embedding(t, {}, cache, seq, ws, logits, {},
                                        normed);
                rows.push_back(normed);
            } else {
                model.forward(t, cache, seq, ws, logits);
                rows.emplace_back(ws.xb.begin(), ws.xb.begin() + E);
            }
        }
        cache.release(seq);
        return rows;
    };
    const char* cpu =
        locus::backend::find_backend("neon") != nullptr ? "neon" : "scalar";
    const auto want = run(cpu, false);
    for (const bool embedding : {false, true}) {
        for (const bool on : {true, false}) {
            CAPTURE(embedding, on);
            locus::backend::metal::set_batch_invariant(on);
            model.use_backend(*locus::backend::find_backend("metal"));
            REQUIRE(model.metal_forward_supported());
            const std::uint64_t multi0 =
                locus::model::TransformerModel::metal_multi_tokens();
            const auto got = run("metal", embedding);
            // The mode on sends every token through metal_forward_multi.
            CHECK(locus::model::TransformerModel::metal_multi_tokens() -
                      multi0 ==
                  (on ? n : 0));
            for (std::uint32_t p = 0; p < n; ++p) {
                CAPTURE(p);
                float worst = 0.0f, scale = 0.0f;
                for (std::uint32_t i = 0; i < E; ++i) {
                    worst =
                        std::max(worst, std::abs(got[p][i] - want[p][i]));
                    scale = std::max(scale, std::abs(want[p][i]));
                }
                REQUIRE(scale > 0.0f);
                CHECK(worst <= 1e-4f * scale);
            }
        }
    }
    // The span changes nothing else. With the mode on, forward() (which
    // passes it) and the batched decode of one sequence (which does not)
    // both take metal_forward_multi: the same logits bit for bit.
    locus::backend::metal::set_batch_invariant(true);
    model.use_backend(*locus::backend::find_backend("metal"));
    const auto steps = [&](bool decode) {
        auto cache = model.make_cache();
        auto ws = model.make_workspace();
        locus::kv::PagedKvCache::Seq seq;
        REQUIRE(cache.ensure_capacity(seq, n));
        std::vector<locus::kv::PagedKvCache::Seq*> one{&seq};
        std::vector<float> logits(hp.n_vocab);
        std::vector<std::vector<float>> all;
        const std::uint64_t multi0 =
            locus::model::TransformerModel::metal_multi_tokens();
        for (const auto t : toks) {
            if (decode) {
                const std::vector<locus::tok::TokenId> tk{t};
                model.forward_batch_decode(tk, cache, one, ws, logits);
            } else {
                model.forward(t, cache, seq, ws, logits);
            }
            all.push_back(logits);
        }
        CHECK(locus::model::TransformerModel::metal_multi_tokens() -
                  multi0 ==
              n);
        cache.release(seq);
        return all;
    };
    CHECK(steps(false) == steps(true));
}

// i#867: with no --backend and no LOCUS_BACKEND, a host with Metal runs
// a model on Metal when metal_forward takes it, else on Vulkan where
// usable, else best_backend(); an explicit choice wins.
TEST_CASE("the default backend follows metal_forward's gate",
          "[metal][backend]") {
    // The test's own default: put LOCUS_BACKEND back after.
    struct EnvGuard {
        std::string old;
        bool had = false;
        EnvGuard() {
            if (const char* e = std::getenv("LOCUS_BACKEND")) {
                old = e;
                had = true;
            }
            ::unsetenv("LOCUS_BACKEND");
        }
        ~EnvGuard() {
            if (had) {
                ::setenv("LOCUS_BACKEND", old.c_str(), 1);
            }
        }
    } guard;
    using locus::kv::KvType;
    const auto* mt = locus::backend::find_backend("metal");
    const bool metal = mt != nullptr && mt->available;
    // Where Metal does not take a model: Vulkan, if usable.
    const auto* vk = locus::backend::find_backend("vulkan");
    const std::string best =
        metal && vk != nullptr && vk->available && vk->selectable
            ? "vulkan"
            : std::string(locus::backend::best_backend().name);

    // Off Apple, a usable CUDA device takes what cuda_forward takes
    // (i#1253), qwen2 among them.
    const auto* cu = locus::backend::find_backend("cuda");
    const bool cuda = cu != nullptr && cu->available && cu->selectable;
    const std::string first = metal ? "metal" : cuda ? "cuda" : best;

    const auto img = qwen_tiny::lm("qwen2");
    const auto g = locus::gguf::GgufFile::parse(img);
    auto model = locus::model::TransformerModel::load(g);
    // qwen2's attention is one metal_forward takes. The boot line's
    // reason comes with the pick.
    std::string why;
    CHECK(model.use_backend_for("", KvType::kF32, &why).name == first);
    CHECK(model.active_backend().name == first);
    if (metal) {
        CHECK(why == "default; metal_forward takes this model");
    }
    // An f16 cache too (i#1245: the tools' default on Metal; cuda_forward
    // takes it as well, i#1441).
    CHECK(model.use_backend_for("", KvType::kF16, &why).name == first);
    // metal_forward declines a quantized cache.
    CHECK(model.use_backend_for("", KvType::kQ8, &why).name == best);
    if (metal) {
        CHECK(why == "default; metal_forward does not take this model: "
                     "a q8 KV cache (metal_forward takes f32 and f16); metal "
                     "would be used if it did");
    }
    // An explicit choice wins.
    const char* cpu =
        locus::backend::find_backend("neon") != nullptr ? "neon" : "scalar";
    CHECK(model.use_backend_for(cpu, KvType::kF32, &why).name == cpu);
    CHECK(why == "--backend");

    // qwen2vl's M-RoPE is not one metal_forward takes, and the reason
    // is the gate's own.
    const auto img_vl = qwen_tiny::lm("qwen2vl");
    const auto g_vl = locus::gguf::GgufFile::parse(img_vl);
    auto vl = locus::model::TransformerModel::load(g_vl);
    CHECK(vl.use_backend_for("", KvType::kF32, &why).name == best);
    if (metal) {
        CHECK(why.find("qwen2vl's M-RoPE") != std::string::npos);
        vl.use_backend(*mt);
        CHECK(vl.metal_forward_why_not() == "qwen2vl's M-RoPE");
        CHECK_FALSE(vl.metal_forward_supported());
    }
}

// i#1074: the prefill matmuls alone, at Llama 3.2 1B's layer shapes and
// 983 tokens, to compare with a whole prefill (locus-run --timing).
TEST_CASE("bench: metal prefill matmuls at Llama 1B's shapes",
          "[.bench][metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    const std::uint32_t n_tok = 983;
    // q, k, v, o, gate, up, down: rows x cols.
    const std::pair<std::uint32_t, std::uint32_t> shapes[] = {
        {2048, 2048}, {512, 2048},  {512, 2048}, {2048, 2048},
        {8192, 2048}, {8192, 2048}, {2048, 8192}};
    for (const TensorType ty : {TensorType::kQ4_K, TensorType::kQ8_0}) {
        double total = 0.0, flops = 0.0;
        for (const auto& [rows, cols] : shapes) {
            const auto w = random_weights(ty, rows, cols, rows);
            std::vector<float> x(std::size_t{n_tok} * cols, 0.25f);
            Context::Buffer wb = ctx.upload(w);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            std::vector<float> o(std::size_t{n_tok} * rows);
            Context::Buffer ob = ctx.upload(std::as_bytes(std::span(o)));
            const auto run = [&] {
                std::lock_guard lk(mb::device_mutex());
                REQUIRE(mb::record_matmul(ctx, ty, rows, cols, n_tok, wb, 0,
                                          xb, 0, cols, ob, 0, rows, false));
            };
            run();  // warm up
            const int reps = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run();
            const double s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count() /
                             reps;
            total += s;
            flops += 2.0 * rows * cols * n_tok;
            WARN(static_cast<int>(ty) << " " << rows << "x" << cols << ": "
                                      << s * 1e3 << " ms, "
                                      << 2.0 * rows * cols * n_tok / s / 1e12
                                      << " TFLOP/s");
            ctx.free(wb);
            ctx.free(xb);
            ctx.free(ob);
        }
        WARN(static_cast<int>(ty) << " one layer " << total * 1e3
                                  << " ms, 16 layers " << 16 * total * 1e3
                                  << " ms, " << flops / total / 1e12
                                  << " TFLOP/s");
    }
}

// i#1184: for N sequences' decode, one matmul over N rows (each weight
// read once) against N matvecs, at Llama 1B's shapes.
TEST_CASE("bench: metal matmul against matvecs for a few rows",
          "[.bench][metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    for (const TensorType ty :
         {TensorType::kQ8_0, TensorType::kQ4_K, TensorType::kQ6_K}) {
        for (const auto& [rows, cols] :
             {std::pair<std::uint32_t, std::uint32_t>{2048, 2048},
              {8192, 2048}, {2048, 8192}}) {
            const auto w = random_weights(ty, rows, cols, rows);
            Context::Buffer wb = ctx.upload(w);
            std::vector<float> x(std::size_t{8} * cols, 0.25f);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            std::vector<float> o(std::size_t{8} * rows);
            Context::Buffer ob = ctx.upload(std::as_bytes(std::span(o)));
            for (const std::uint32_t n : {1u, 2u, 4u, 8u}) {
                // 50 of each in one command batch, as a forward runs.
                const auto time = [&](auto&& f) {
                    std::lock_guard lk(mb::device_mutex());
                    ctx.begin_batch();
                    f();
                    ctx.end_batch();
                    const auto t0 = std::chrono::steady_clock::now();
                    ctx.begin_batch();
                    for (int i = 0; i < 50; ++i) f();
                    ctx.end_batch();
                    return std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count() /
                           50 * 1e6;
                };
                const double mm = time([&] {
                    REQUIRE(mb::record_matmul(ctx, ty, rows, cols, n, wb, 0,
                                              xb, 0, cols, ob, 0, rows,
                                              false));
                });
                const double cols_us = time([&] {
                    if (!mb::record_matvec_cols(ctx, ty, rows, cols, wb, 0,
                                                xb, 0, cols, ob, 0, rows, n,
                                                false, nullptr, 0.0f,
                                                true)) {
                        for (std::uint32_t t = 0; t < n; ++t) {
                            mb::record_matvec(ctx, ty, rows, cols, wb, 0,
                                              xb, t * cols, ob,
                                              std::uint64_t{t} * rows,
                                              false);
                        }
                    }
                });
                const double mv = time([&] {
                    for (std::uint32_t t = 0; t < n; ++t) {
                        mb::record_matvec(ctx, ty, rows, cols, wb, 0, xb,
                                          t * cols, ob,
                                          std::uint64_t{t} * rows, false);
                    }
                });
                WARN(static_cast<int>(ty) << " " << rows << "x" << cols
                                          << " n=" << n << ": matmul " << mm
                                          << " us, matvecs " << mv
                                          << " us, cols " << cols_us
                                          << " us");
            }
            ctx.free(wb);
            ctx.free(xb);
            ctx.free(ob);
        }
    }
}

// i#1184: a matvec over several activation columns gives, for each
// column, what its own matvec gives (within rounding: the lanes split
// the blocks differently), for every column count up to 8, rows off
// the kernel's 32-row groups, strided columns and accumulate.
TEST_CASE("metal matvec over columns matches a matvec a column",
          "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    std::mt19937 rng(1184);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const TensorType ty :
         {TensorType::kQ8_0, TensorType::kQ4_K, TensorType::kQ6_K}) {
        for (const auto& [rows, cols] :
             {std::pair<std::uint32_t, std::uint32_t>{37, 256},
              {200, 1024}, {1027, 2048}}) {
            const auto w = random_weights(ty, rows, cols, rows);
            Context::Buffer wb = ctx.upload(w);
            const std::uint32_t xs = cols + 8, os = rows + 4;
            std::vector<float> x(std::size_t{8} * xs), init(8 * os);
            for (auto& v : x) v = dist(rng);
            for (auto& v : init) v = dist(rng);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            for (std::uint32_t n = 1; n <= 8; ++n) {
                // Q6_K's kernel from 4 columns; Q4_K has none.
                const bool has = ty == TensorType::kQ8_0 ||
                                 (ty == TensorType::kQ6_K && n >= 4);
                if (!has) {
                    std::lock_guard lk(mb::device_mutex());
                    CHECK_FALSE(mb::record_matvec_cols(
                        ctx, ty, rows, cols, wb, 0, xb, 0, xs, xb, 0, os, n,
                        false, nullptr, 0.0f, true));
                    continue;
                }
                for (const bool acc : {false, true}) {
                    CAPTURE(static_cast<int>(ty), rows, cols, n, acc);
                    const bool kq = ty != TensorType::kQ8_0;
                    Context::Buffer o1 =
                        ctx.upload(std::as_bytes(std::span(init)));
                    Context::Buffer o2 =
                        ctx.upload(std::as_bytes(std::span(init)));
                    {
                        std::lock_guard lk(mb::device_mutex());
                        REQUIRE(mb::record_matvec_cols(
                            ctx, ty, rows, cols, wb, 0, xb, 0, xs, o1, 0, os,
                            n, acc, nullptr, 0.0f, true));
                        for (std::uint32_t c = 0; c < n; ++c) {
                            mb::record_matvec(ctx, ty, rows, cols, wb, 0, xb,
                                              c * xs, o2,
                                              std::uint64_t{c} * os, acc);
                        }
                    }
                    const auto* a = static_cast<const float*>(o1.data);
                    const auto* b = static_cast<const float*>(o2.data);
                    for (std::uint32_t c = 0; c < 8; ++c) {
                        for (std::uint32_t r = 0; r < os; ++r) {
                            const std::size_t i = std::size_t{c} * os + r;
                            if (c < n && r < rows && !kq) {
                                // Q8_0: mv_q8_0's own arithmetic a
                                // column, so its bits (one column can
                                // then run mv_q8_0 itself).
                                REQUIRE(a[i] == b[i]);
                            } else if (c < n && r < rows) {
                                // Q6_K: w = d s q per weight here,
                                // its matvec's order otherwise, so a
                                // little more rounding.
                                REQUIRE(a[i] == Catch::Approx(b[i])
                                                    .margin(5e-4)
                                                    .epsilon(1e-5));
                            } else {
                                // Other columns and the stride's padding
                                // are untouched.
                                REQUIRE(a[i] == init[i]);
                            }
                        }
                    }
                    ctx.free(o1);
                    ctx.free(o2);
                }
                if (ty == TensorType::kQ8_0) {
                    // With the RMSNorm folded in: column 0 against
                    // mv_q8_0_pn, bit for bit (the fused matvec reads x
                    // from offset 0 only).
                    CAPTURE(rows, cols, n);
                    std::vector<float> g(cols);
                    for (auto& v : g) v = dist(rng);
                    Context::Buffer gb =
                        ctx.upload(std::as_bytes(std::span(g)));
                    Context::Buffer o1 =
                        ctx.upload(std::as_bytes(std::span(init)));
                    Context::Buffer o2 =
                        ctx.upload(std::as_bytes(std::span(init)));
                    {
                        std::lock_guard lk(mb::device_mutex());
                        REQUIRE(mb::record_matvec_cols(
                            ctx, ty, rows, cols, wb, 0, xb, 0, xs, o1, 0, os,
                            n, false, &gb, 1e-5f, true));
                        mb::MvFuse f;
                        f.norm_w = &gb;
                        f.eps = 1e-5f;
                        REQUIRE(mb::record_matvec_fused(ctx, ty, rows, cols,
                                                        wb, 0, xb, 0, o2, 0,
                                                        f));
                    }
                    const auto* a = static_cast<const float*>(o1.data);
                    const auto* b = static_cast<const float*>(o2.data);
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        REQUIRE(a[r] == b[r]);
                    }
                    ctx.free(o1);
                    ctx.free(o2);
                    ctx.free(gb);
                }
            }
            ctx.free(wb);
            ctx.free(xb);
        }
    }
}

// i#1184: forward_batch_decode on Metal runs up to 8 sequences through
// one forward (each matrix read once for all of them); a sequence's
// logits track its own metal_forward, at its own length (one past 512
// tokens, so its attention is the split one), and the KV it wrote
// serves the next step. A MoE model keeps a forward a sequence. With
// the batch-invariant mode off, so the reference is metal_forward
// (on, a lone sequence takes the batched forward too:
// test_batch_invariance.cpp).
TEST_CASE("metal decode over several sequences tracks one at a time",
          "[metal][e2e]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    using locus::kv::PagedKvCache;
    struct Mode {
        Mode() { locus::backend::metal::set_batch_invariant(false); }
        ~Mode() { locus::backend::metal::reset_batch_invariant(); }
    } const mode;
    int ran = 0;
    for (const char* name :
         {"llama-3.2-1b-q8_0.gguf", "llama-3.2-1b-q4_k_m.gguf",
          "qwen2.5-0.5b-instruct-q8_0.gguf",
          "Qwen1.5-MoE-A2.7B.Q4_K_M.gguf"}) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + name;
        if (!std::filesystem::exists(path)) {
            WARN(path << " absent: skipped");
            continue;
        }
        ++ran;
        CAPTURE(name);
        auto g = locus::gguf::GgufFile::open(path);
        auto model = locus::model::TransformerModel::load(g);
        model.use_backend(*locus::backend::find_backend("metal"));
        const bool moe = model.hparams().n_expert > 0;
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        const std::uint32_t nv = model.hparams().n_vocab;
        std::string long_text;
        for (int i = 0; i < 60; ++i) {
            long_text += "The quick brown fox jumps over the lazy dog. ";
        }
        const std::vector<std::string> texts{
            "Hello", "Once upon a time, in a land far away,", long_text,
            "def fib(n):\n    return", "The capital of France is",
            "1, 2, 3, 4, 5,", "Water boils at", "Roses are red,"};
        for (const std::size_t n : {std::size_t{3}, std::size_t{8}}) {
            CAPTURE(n);
            // Each sequence prefilled, then two decode steps of one
            // forward a sequence, each fed its own argmax.
            const auto run = [&] {
                auto cache = model.make_cache();
                auto ws = model.make_workspace();
                std::vector<PagedKvCache::Seq> seqs(n);
                std::vector<PagedKvCache::Seq*> ptrs;
                std::vector<locus::tok::TokenId> next(n);
                std::vector<float> lg(nv);
                for (std::size_t c = 0; c < n; ++c) {
                    const auto ids = tok->encode(texts[c], true);
                    REQUIRE(cache.ensure_capacity(
                        seqs[c], static_cast<std::uint32_t>(ids.size()) + 2));
                    model.forward_batch(ids, cache, seqs[c], ws, lg);
                    next[c] = locus::model::argmax(std::span<const float>(lg));
                    ptrs.push_back(&seqs[c]);
                }
                std::vector<std::vector<float>> steps;
                for (int step = 0; step < 2; ++step) {
                    std::vector<float> out(n * nv);
                    for (std::size_t c = 0; c < n; ++c) {
                        model.forward(next[c], cache, seqs[c], ws,
                                      {out.data() + c * nv, nv});
                    }
                    steps.push_back(out);
                    for (std::size_t c = 0; c < n; ++c) {
                        next[c] = locus::model::argmax(std::span<const float>(
                            out.data() + c * nv, nv));
                    }
                }
                for (auto& sq : seqs) {
                    cache.release(sq);
                }
                return steps;
            };
            const auto one = run();
            const std::uint64_t before =
                locus::model::TransformerModel::metal_multi_tokens();
            // The batched run feeds the tokens the first run chose: its
            // first step from the prefill (same in both), its second
            // from the first run's step-1 argmax.
            const auto batched = [&] {
                auto cache = model.make_cache();
                auto ws = model.make_workspace();
                std::vector<PagedKvCache::Seq> seqs(n);
                std::vector<PagedKvCache::Seq*> ptrs;
                std::vector<locus::tok::TokenId> next(n);
                std::vector<float> lg(nv);
                for (std::size_t c = 0; c < n; ++c) {
                    const auto ids = tok->encode(texts[c], true);
                    REQUIRE(cache.ensure_capacity(
                        seqs[c], static_cast<std::uint32_t>(ids.size()) + 2));
                    model.forward_batch(ids, cache, seqs[c], ws, lg);
                    next[c] = locus::model::argmax(std::span<const float>(lg));
                    ptrs.push_back(&seqs[c]);
                }
                std::vector<std::vector<float>> steps;
                for (int step = 0; step < 2; ++step) {
                    std::vector<float> out(n * nv);
                    model.forward_batch_decode(next, cache, ptrs, ws, out);
                    steps.push_back(out);
                    for (std::size_t c = 0; c < n; ++c) {
                        next[c] = locus::model::argmax(std::span<const float>(
                            one[0].data() + c * nv, nv));
                    }
                }
                for (std::size_t c = 0; c < n; ++c) {
                    REQUIRE(seqs[c].n_tokens ==
                            tok->encode(texts[c], true).size() + 2);
                    cache.release(seqs[c]);
                }
                return steps;
            }();
            const std::uint64_t multi =
                locus::model::TransformerModel::metal_multi_tokens() - before;
            CHECK(multi == (moe ? 0 : 2 * n));
            for (int step = 0; step < 2; ++step) {
                for (std::size_t c = 0; c < n; ++c) {
                    CAPTURE(step, c);
                    const std::span<const float> a(
                        batched[step].data() + c * nv, nv);
                    const std::span<const float> b(
                        one[step].data() + c * nv, nv);
                    CHECK(locus::model::argmax(a) ==
                          locus::model::argmax(b));
                    float worst = 0.0f, scale = 0.0f;
                    for (std::size_t r = 0; r < nv; ++r) {
                        worst = std::max(worst, std::abs(a[r] - b[r]));
                        scale = std::max(scale, std::abs(b[r]));
                    }
                    CHECK(worst <= 0.01f * scale);
                }
            }
        }
    }
    if (ran == 0) {
        SKIP("no test models");
    }
}

// i#1074: --kv-type f16 on Metal. The GPU forward (prefill, decode and
// several sequences at once) reads and writes the pool as halves; it
// tracks the CPU's f16 path (the per-op one, whose codec rounds to the
// same halves), and the pool's bytes hold the CPU codec's layout.
TEST_CASE("metal f16 KV tracks the CPU's f16 path", "[metal][e2e]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    using locus::kv::KvType;
    using locus::kv::PagedKvCache;
    struct Mode {
        Mode() { locus::backend::metal::set_batch_invariant(false); }
        ~Mode() { locus::backend::metal::reset_batch_invariant(); }
    } const mode;
    int ran = 0;
    for (const char* name :
         {"llama-3.2-1b-q8_0.gguf", "llama-3.2-1b-q4_k_m.gguf",
          "qwen2.5-0.5b-instruct-q8_0.gguf"}) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + name;
        if (!std::filesystem::exists(path)) {
            WARN(path << " absent: skipped");
            continue;
        }
        ++ran;
        CAPTURE(name);
        auto g = locus::gguf::GgufFile::open(path);
        auto model = locus::model::TransformerModel::load(g);
        model.use_q8k_activations(false);  // the f32 CPU reference
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        const std::uint32_t nv = model.hparams().n_vocab;
        // Past 512 positions, so the next token's decode takes the
        // split attention.
        std::string text;
        for (int i = 0; i < 60; ++i) {
            text += "The quick brown fox jumps over the lazy dog. ";
        }
        const auto ids = tok->encode(text, true);
        REQUIRE(ids.size() > 512);
        const auto close = [&](std::span<const float> a,
                               std::span<const float> b) {
            CHECK(locus::model::argmax(a) == locus::model::argmax(b));
            float worst = 0.0f, scale = 0.0f;
            for (std::size_t r = 0; r < a.size(); ++r) {
                worst = std::max(worst, std::abs(a[r] - b[r]));
                scale = std::max(scale, std::abs(b[r]));
            }
            CHECK(worst <= 0.01f * scale);
        };
        // The prompt, then one decode step: (prompt logits, next logits).
        const auto run = [&](std::string_view be, KvType kt) {
            model.use_backend(*locus::backend::find_backend(be));
            auto cache = model.make_cache(0, kt);
            REQUIRE(cache.geometry().kv_type == kt);
            auto ws = model.make_workspace();
            PagedKvCache::Seq seq;
            REQUIRE(cache.ensure_capacity(
                seq, static_cast<std::uint32_t>(ids.size()) + 1));
            std::vector<float> lg(nv), next(nv);
            model.forward_batch(ids, cache, seq, ws, lg);
            model.forward(locus::model::argmax(std::span<const float>(lg)),
                          cache, seq, ws, next);
            cache.release(seq);
            return std::pair(lg, next);
        };
        const auto cpu = run(locus::backend::best_backend().name,
                             KvType::kF16);
        const std::uint64_t before =
            locus::model::TransformerModel::metal_forward_tokens();
        const auto gpu = run("metal", KvType::kF16);
        // The prompt and the next token ran on the GPU forward.
        CHECK(locus::model::TransformerModel::metal_forward_tokens() -
                  before ==
              ids.size() + 1);
        close(gpu.first, cpu.first);
        close(gpu.second, cpu.second);
        // And f16 tracks f32 on the GPU (rounding K / V only).
        const auto f32 = run("metal", KvType::kF32);
        close(gpu.second, f32.second);

        // The GPU's halves sit where the CPU codec reads them: a short
        // prompt's K and V rows, read back with load_row, are the f32
        // run's rows rounded (one row a layer, at the last position).
        {
            model.use_backend(*locus::backend::find_backend("metal"));
            const auto few = tok->encode("Roses are red,", true);
            const auto last = static_cast<std::uint32_t>(few.size() - 1);
            auto c32 = model.make_cache(0, KvType::kF32);
            auto c16 = model.make_cache(0, KvType::kF16);
            auto ws = model.make_workspace();
            PagedKvCache::Seq s32, s16;
            REQUIRE(c32.ensure_capacity(s32, last + 1));
            REQUIRE(c16.ensure_capacity(s16, last + 1));
            std::vector<float> lg(nv);
            model.forward_batch(few, c32, s32, ws, lg);
            model.forward_batch(few, c16, s16, ws, lg);
            const std::uint32_t kvd = c32.geometry().kv_dim;
            std::vector<float> a(kvd), b(kvd);
            for (std::uint32_t l = 0; l < model.hparams().n_layers; ++l) {
                for (const bool v : {false, true}) {
                    CAPTURE(l, v);
                    c32.load_row(s32, l, last, v, a);
                    c16.load_row(s16, l, last, v, b);
                    float worst = 0.0f, scale = 0.0f;
                    for (std::uint32_t i = 0; i < kvd; ++i) {
                        worst = std::max(worst, std::abs(a[i] - b[i]));
                        scale = std::max(scale, std::abs(a[i]));
                    }
                    // Half rounding (2^-11 relative) and the two runs'
                    // own differences in the layers before.
                    CHECK(worst <= 0.02f * scale);
                }
            }
            c32.release(s32);
            c16.release(s16);
        }

        // Three sequences decoded at once track one at a time, f16.
        model.use_backend(*locus::backend::find_backend("metal"));
        const std::vector<std::string> texts{
            "Hello", "Once upon a time, in a land far away,", text};
        const auto decode = [&](bool together) {
            auto cache = model.make_cache(0, KvType::kF16);
            auto ws = model.make_workspace();
            std::vector<PagedKvCache::Seq> seqs(texts.size());
            std::vector<PagedKvCache::Seq*> ptrs;
            std::vector<locus::tok::TokenId> next;
            std::vector<float> lg(nv);
            for (std::size_t c = 0; c < texts.size(); ++c) {
                const auto t = tok->encode(texts[c], true);
                REQUIRE(cache.ensure_capacity(
                    seqs[c], static_cast<std::uint32_t>(t.size()) + 1));
                model.forward_batch(t, cache, seqs[c], ws, lg);
                next.push_back(
                    locus::model::argmax(std::span<const float>(lg)));
                ptrs.push_back(&seqs[c]);
            }
            std::vector<float> out(texts.size() * nv);
            if (together) {
                model.forward_batch_decode(next, cache, ptrs, ws, out);
            } else {
                for (std::size_t c = 0; c < texts.size(); ++c) {
                    model.forward(next[c], cache, seqs[c], ws,
                                  {out.data() + c * nv, nv});
                }
            }
            for (auto& sq : seqs) {
                cache.release(sq);
            }
            return out;
        };
        const auto one = decode(false);
        const std::uint64_t mb =
            locus::model::TransformerModel::metal_multi_tokens();
        const auto many = decode(true);
        CHECK(locus::model::TransformerModel::metal_multi_tokens() - mb ==
              texts.size());
        for (std::size_t c = 0; c < texts.size(); ++c) {
            CAPTURE(c);
            close(std::span<const float>(many).subspan(c * nv, nv),
                  std::span<const float>(one).subspan(c * nv, nv));
        }
    }
    if (ran == 0) {
        SKIP("no test models");
    }
}

// i#1074: a Metal run's disk prefix key names its KV type, so an f16
// run's file is not an f32 run's, nor the reverse; and the switches
// that send it to the per-op path (LOCUS_METAL_FORWARD=0) or to other
// kernels, so a per-op f16 file is not the GPU forward's.
TEST_CASE("metal disk prefix key: the KV type and the forward's switches",
          "[metal][disk_prefix]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const std::string path =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/llama-3.2-1b-q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("llama-3.2-1b-q8_0.gguf absent");
    }
    using locus::engine::DiskKey;
    using locus::engine::DiskPrefixStore;
    using locus::kv::KvType;
    auto g = locus::gguf::GgufFile::open(path);
    auto model = locus::model::TransformerModel::load(g);
    model.use_backend(*locus::backend::find_backend("metal"));
    const auto key = [&](KvType t, std::size_t& bb) {
        return locus::engine::disk_key_for(g, path, model, t, bb);
    };
    std::size_t bb16 = 0, bb32 = 0;
    const DiskKey k16 = key(KvType::kF16, bb16);
    const DiskKey k32 = key(KvType::kF32, bb32);
    REQUIRE(k16.kv_type == KvType::kF16);
    REQUIRE(k32.kv_type == KvType::kF32);
    REQUIRE(bb16 * 2 == bb32);  // the same layout, in halves

    const auto dir = std::filesystem::temp_directory_path() /
                     ("locus-metal-key-" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    std::vector<locus::tok::TokenId> prompt(40);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<locus::tok::TokenId>(100 + i);
    }
    const std::uint32_t nb = 2;  // 32 of the 40 tokens (16 a block)
    // A file written under `w` (blocks of wb bytes) is found under `w`
    // and not under `r`.
    const auto misses = [&](const DiskKey& w, std::size_t wb,
                            const DiskKey& r, std::size_t rb) {
        std::filesystem::remove_all(dir);
        std::vector<std::vector<std::uint8_t>> blk(
            nb, std::vector<std::uint8_t>(wb, 7));
        std::vector<const std::uint8_t*> src;
        for (const auto& b : blk) {
            src.push_back(b.data());
        }
        {
            DiskPrefixStore s(dir, w, wb, std::uint64_t{1} << 30);
            REQUIRE(s.write(prompt, nb, src));
            REQUIRE(s.find(prompt) == nb);
        }
        DiskPrefixStore s(dir, r, rb, std::uint64_t{1} << 30);
        return s.find(prompt) == 0;
    };
    CHECK(misses(k16, bb16, k32, bb32));
    CHECK(misses(k32, bb32, k16, bb16));

    // Each switch that picks the per-op path or other kernels.
    for (const char* var :
         {"LOCUS_METAL_FORWARD", "LOCUS_METAL_ATTN_MMA",
          "LOCUS_METAL_ATTN_SPLIT", "LOCUS_METAL_MULTI",
          "LOCUS_METAL_NORM_FOLD"}) {
        CAPTURE(var);
        setenv(var, "0", 1);
        std::size_t bb = 0;
        const DiskKey off = key(KvType::kF16, bb);
        unsetenv(var);
        CHECK(off.overrides != k16.overrides);
        CHECK(misses(off, bb, k16, bb16));
    }
    std::filesystem::remove_all(dir);
}

// i#1184: decode tokens / s over N sequences, one forward for all
// against one a sequence (LOCUS_METAL_MULTI=0). Hidden: a benchmark.
TEST_CASE("bench: metal decode over several sequences", "[.bench][metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    using locus::kv::PagedKvCache;
    for (const char* name :
         {"llama-3.2-1b-q8_0.gguf", "llama-3.2-1b-q4_k_m.gguf"}) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + name;
        if (!std::filesystem::exists(path)) {
            continue;
        }
        auto g = locus::gguf::GgufFile::open(path);
        auto model = locus::model::TransformerModel::load(g);
        model.use_backend(*locus::backend::find_backend("metal"));
        const std::uint32_t nv = model.hparams().n_vocab;
        const std::vector<locus::tok::TokenId> prompt(128, 791);
        constexpr int kSteps = 64;
        for (const std::size_t n :
             {std::size_t{1}, std::size_t{4}, std::size_t{8}}) {
            for (const bool multi : {false, true}) {
                if (!multi) {
                    setenv("LOCUS_METAL_MULTI", "0", 1);
                }
                auto cache = model.make_cache();
                auto ws = model.make_workspace();
                std::vector<PagedKvCache::Seq> seqs(n);
                std::vector<PagedKvCache::Seq*> ptrs;
                std::vector<float> lg(nv), out(n * nv);
                for (auto& sq : seqs) {
                    REQUIRE(cache.ensure_capacity(sq, 128 + kSteps + 8));
                    model.forward_batch(prompt, cache, sq, ws, lg);
                    ptrs.push_back(&sq);
                }
                std::vector<locus::tok::TokenId> next(n, 791);
                model.forward_batch_decode(next, cache, ptrs, ws, out);
                const auto t0 = std::chrono::steady_clock::now();
                for (int s = 0; s < kSteps; ++s) {
                    model.forward_batch_decode(next, cache, ptrs, ws, out);
                }
                const double sec = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() - t0)
                                       .count();
                unsetenv("LOCUS_METAL_MULTI");
                std::printf("%s n=%zu %s: %.1f tok/s (%.2f ms a step)\n",
                            name, n, multi ? "multi" : "one a seq",
                            n * kSteps / sec, 1e3 * sec / kSteps);
                for (auto& sq : seqs) {
                    cache.release(sq);
                }
            }
        }
    }
}

// A hidden bench (i#1074): the prefill matmul on Llama 3.2 1B's shapes
// (512 tokens), 10 copies in one batch after a warm one; prints TFLOPS
// per type and shape. Run: locus_tests "[.metal-mm-bench]".
TEST_CASE("metal prefill matmul throughput", "[.metal-mm-bench]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    namespace mb = locus::backend::metal;
    Context& ctx = Context::get();
    constexpr std::uint32_t kTok = 512;
    constexpr int kReps = 10;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const TensorType ty :
         {TensorType::kQ4_K, TensorType::kQ6_K, TensorType::kQ8_0}) {
        double flop = 0, sec = 0;
        for (const auto& [rows, cols] :
             {std::pair<std::uint32_t, std::uint32_t>{2048, 2048},
              {512, 2048}, {8192, 2048}, {2048, 8192}}) {
            const auto w = random_weights(ty, rows, cols, 1);
            std::vector<float> x(std::size_t{kTok} * cols);
            for (auto& v : x) {
                v = dist(rng);
            }
            Context::Buffer wb = ctx.upload(w);
            Context::Buffer xb = ctx.upload(std::as_bytes(std::span(x)));
            Context::Buffer ob =
                ctx.alloc(std::size_t{kTok} * rows * sizeof(float));
            std::lock_guard lk(mb::device_mutex());
            const auto run = [&](int reps) {
                ctx.begin_batch();
                for (int i = 0; i < reps; ++i) {
                    REQUIRE(mb::record_matmul(ctx, ty, rows, cols, kTok, wb,
                                              0, xb, 0, cols, ob, 0, rows,
                                              false));
                }
                ctx.end_batch();
            };
            run(1);
            const auto t0 = std::chrono::steady_clock::now();
            run(kReps);
            const double s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            const double f = 2.0 * rows * cols * kTok * kReps;
            std::printf("type %d %5u x %5u: %.2f TFLOPS\n",
                        static_cast<int>(ty), rows, cols, f / s * 1e-12);
            flop += f;
            sec += s;
            ctx.free(wb);
            ctx.free(xb);
            ctx.free(ob);
        }
        std::printf("type %d all shapes: %.2f TFLOPS\n",
                    static_cast<int>(ty), flop / sec * 1e-12);
    }
}

#ifdef __APPLE__
// R32: begin_batch made its command buffer and encoder autoreleased,
// outside any pool, so on a thread with no pool (the test runner's, a
// server worker's) every batch kept them for good.
TEST_CASE("metal batches do not pile up autoreleased buffers", "[metal]") {
    if (!Context::usable()) {
        SKIP("no Metal device");
    }
    const auto footprint = [] {
        task_vm_info_data_t vm{};
        mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
        task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm), &n);
        return static_cast<double>(vm.phys_footprint) / (1 << 20);
    };
    Context& ctx = Context::get();
    const auto run = [&](int n) {
        for (int i = 0; i < n; ++i) {
            std::lock_guard lk(locus::backend::metal::device_mutex());
            ctx.begin_batch();
            ctx.end_batch();
        }
    };
    run(1000);  // warm: the queue's own pools settle
    const double before = footprint();
    // M4 Max: without the pool, 20000 batches grew it 3.3 MB (170 B a
    // batch); with it, under 0.3 MB for 40000.
    run(40000);
    const double grew = footprint() - before;
    WARN("40000 empty batches: footprint +" << grew << " MB");
    CHECK(grew < 3.0);
}
#endif
