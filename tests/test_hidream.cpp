// HiDream-O1-Image (i#1469). i#1481: the converted language model.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/image/hidream.hpp"
#include "locus/image/hidream_sampler.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"
#include "qwen_tiny.hpp"

using locus::model::TransformerModel;
using Seq = locus::kv::PagedKvCache::Seq;

namespace {

const std::string kGolden = std::string(LOCUS_SOURCE_DIR) + "/tests/golden/";

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    REQUIRE(f.good());
    const auto n = static_cast<std::size_t>(f.tellg()) / 4;
    std::vector<float> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),
           static_cast<std::streamsize>(n * 4));
    return v;
}

}  // namespace

// i#1481: HiDream-O1-Image's Qwen3-VL language model cut to 2 layers
// (scripts/image/convert-hidream-o1.py --blocks 2, BF16, to
// tests/models/hidream-o1-2block-bf16.gguf) against transformers'
// Qwen3VLTextModel on the same weights (the checkpoint's F32 rounded to
// BF16, as the GGUF holds them) in float32
// (scripts/image/make-hidream-text-golden.py; keep TOKENS and STRIDE in
// sync): the last token's logits at every 37th vocabulary id, and its
// argmax. Text positions, so the qwen3vl arch's plain RoPE (i#1476).
TEST_CASE("hidream-o1 language model matches transformers on 2 layers",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    constexpr std::uint32_t kStride = 37;
    const std::vector<locus::tok::TokenId> toks = {9707, 11,  1879,  0,
                                                   576,  11729, 304, 279,
                                                   11794, 13};
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    REQUIRE(model.hparams().n_layers == 2);
    REQUIRE(model.hparams().rope_sections[0] == 24);
    const std::uint32_t V = model.hparams().n_vocab;
    const auto ref = read_f32(kGolden + "hidream_o1_text_2block.f32");
    const std::size_t picks = (V + kStride - 1) / kStride;
    REQUIRE(ref.size() == picks + 1);

    const auto n = static_cast<std::uint32_t>(toks.size());
    auto cache = model.make_cache(16);
    auto ws = model.make_workspace();
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, n));
    std::vector<float> logits(std::size_t{n} * V);
    model.forward_batch(toks, cache, seq, ws, logits, true);
    const float* last = logits.data() + std::size_t{n - 1} * V;

    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < picks; ++i) {
        const double d = double{last[i * kStride]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    err = std::sqrt(err / static_cast<double>(picks));
    norm = std::sqrt(norm / static_cast<double>(picks));
    WARN("logits error rms " << err << ", reference rms " << norm);
    // The same BF16 weights on both sides, float32 sums in another order
    // (~2e-6 seen on the M4 Max).
    CHECK(err <= 1e-4 * norm);
    const auto argmax = static_cast<std::uint32_t>(
        std::max_element(last, last + V) - last);
    CHECK(argmax == static_cast<std::uint32_t>(ref[picks]));
    cache.release(seq);
}

// i#1484: forward_batch's bidirectional chunk on the tiny qwen3vl, after
// a causal prefix. A one-token chunk sees the same rows either way
// (equal bits); in a four-token chunk the first token sees the later
// ones only when bidirectional (different hidden states).
TEST_CASE("forward_batch bidirectional chunk sees its later tokens",
          "[hidream][model]") {
    const auto img = qwen_tiny::qwen3_lm("qwen3vl");
    const auto g = locus::gguf::GgufFile::parse(img);
    const auto m = TransformerModel::load(g);
    const std::uint32_t E = m.hparams().n_embd;
    const std::vector<locus::tok::TokenId> prefix = {3, 17, 42};
    auto run = [&](const std::vector<locus::tok::TokenId>& chunk,
                   bool both) {
        const auto n = static_cast<std::uint32_t>(chunk.size());
        auto cache = m.make_cache();
        auto ws = m.make_workspace();
        Seq seq;
        REQUIRE(cache.ensure_capacity(seq, 3 + n));
        m.forward_batch(prefix, cache, seq, ws, {});
        std::vector<float> h(std::size_t{n} * E);
        m.forward_batch(chunk, cache, seq, ws, h, false, {}, {}, true,
                        both ? locus::model::ChunkAttend::kBidirectional
                             : locus::model::ChunkAttend::kCausal);
        cache.release(seq);
        return h;
    };
    CHECK(run({9}, false) == run({9}, true));
    const std::vector<locus::tok::TokenId> four = {9, 30, 1, 5};
    const auto causal = run(four, false), both = run(four, true);
    CHECK(!std::equal(causal.begin(), causal.begin() + E, both.begin()));
}

// i#1492: supports_bidirectional is true on the CPU backend; on Vulkan
// (where the build and the host have it) it is false and forward_batch
// refuses a bidirectional chunk, so the server can skip HiDream at start.
TEST_CASE("supports_bidirectional follows the backend",
          "[hidream][model]") {
    const auto img = qwen_tiny::qwen3_lm("qwen3vl");
    const auto g = locus::gguf::GgufFile::parse(img);
    auto m = TransformerModel::load(g);
    CHECK(m.supports_bidirectional());
    const auto* vk = locus::backend::find_backend("vulkan");
    if (vk == nullptr || !vk->available) {
        SKIP("no Vulkan device");
    }
    m.use_backend(*vk);
    CHECK_FALSE(m.supports_bidirectional());
    auto cache = m.make_cache();
    auto ws = m.make_workspace();
    Seq seq;
    REQUIRE(cache.ensure_capacity(seq, 2));
    std::vector<float> h(std::size_t{2} * m.hparams().n_embd);
    const std::vector<locus::tok::TokenId> two = {9, 30};
    CHECK_THROWS_AS(
        m.forward_batch(two, cache, seq, ws, h, false, {}, {}, true,
                        locus::model::ChunkAttend::kBidirectional),
        std::invalid_argument);
    cache.release(seq);
}

// i#1484: one denoiser evaluation (prefill once, then the timestep token
// and the patches against the cached prompt, both ways) on the 2-layer
// GGUF against Qwen3VLModel._forward_generation's standard path in
// float32 on the same BF16-rounded weights
// (scripts/image/make-hidream-step-golden.py; keep TOKENS, the grid,
// the seed, the scale and t in sync). A second predict() from the same
// prefix gives the same bits (its rows were dropped).
TEST_CASE("hidream-o1 denoiser step matches the reference on 2 layers",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    constexpr std::uint32_t kGh = 2, kGw = 3;
    constexpr float kT = 0.3f, kScale = 32.0f;
    const std::vector<locus::tok::TokenId> prompt = {
        9707, 11, 1879, 0, 576, 11729, 304, 279, 11794, 13, 151669, 151673};
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto hd = locus::image::HiDreamO1::load(g, model);
    REQUIRE(hd.patch_dim() == 3072);
    REQUIRE(hd.timestep_token() == prompt.back());
    const std::size_t nz = std::size_t{kGh} * kGw * hd.patch_dim();
    std::uint32_t state = 1234;
    auto z = qwen_tiny::lcg(state, nz);
    for (float& v : z) v *= kScale;
    const auto ref = read_f32(kGolden + "hidream_o1_step_2block.f32");
    REQUIRE(ref.size() == nz);

    auto cache = model.make_cache(64);
    auto ws = model.make_workspace();
    Seq seq;
    hd.prefill(model, prompt, cache, seq, ws);
    REQUIRE(seq.n_tokens == prompt.size() - 1);
    const auto n_prompt = static_cast<std::uint32_t>(prompt.size());
    std::vector<float> x0(nz), again(nz);
    hd.predict(model, cache, seq, ws, n_prompt, kGh, kGw, z, kT, x0);
    REQUIRE(seq.n_tokens == prompt.size() - 1);
    hd.predict(model, cache, seq, ws, n_prompt, kGh, kGw, z, kT, again);
    CHECK(again == x0);

    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < nz; ++i) {
        const double d = double{x0[i]} - ref[i];
        err += d * d;
        norm += double{ref[i]} * ref[i];
    }
    err = std::sqrt(err / static_cast<double>(nz));
    norm = std::sqrt(norm / static_cast<double>(nz));
    WARN("x0 error rms " << err << ", reference rms " << norm);
    CHECK(err <= 1e-4 * norm);
    cache.release(seq);
}

// i#1487: the UniPC scheduler loop against the reference's
// FlowUniPCMultistepScheduler driven as generate_image drives it (50
// steps, shift 3, guidance 5), on a fake model
// (scripts/image/make-hidream-sampler-golden.py; keep the constants and
// the fake model in sync): the sigmas, the integer timesteps, then the
// final z. The schedule matches exactly; z within 1e-3 of its RMS, not
// bits (equal bits on the M4 Max, but logs and expm1 of float32 scalars
// may differ by an ulp from torch's elsewhere, and z is rounded to BF16
// at every step, so an ulp can flip a rounding).
TEST_CASE("hidream-o1 unipc sampler matches the reference",
          "[hidream][image]") {
    constexpr std::uint32_t kSteps = 50, kN = 64;
    constexpr float kGuidance = 5.0f, kNoise = 8.0f;
    const auto ref = read_f32(kGolden + "hidream_o1_unipc.f32");
    REQUIRE(ref.size() == (kSteps + 1) + kSteps + kN);
    locus::image::HiDreamUniPC sched(kSteps, 3.0f);
    REQUIRE(sched.sigmas().size() == kSteps + 1);
    for (std::uint32_t i = 0; i <= kSteps; ++i) {
        CHECK(sched.sigmas()[i] == ref[i]);
    }
    for (std::uint32_t i = 0; i < kSteps; ++i) {
        CHECK(static_cast<float>(sched.timesteps()[i]) ==
              ref[kSteps + 1 + i]);
    }
    auto bf16 = [](float x) {
        std::uint32_t u;
        std::memcpy(&u, &x, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        u &= 0xffff0000u;
        std::memcpy(&x, &u, 4);
        return x;
    };
    std::uint32_t state = 99;
    auto z = qwen_tiny::lcg(state, kN);
    for (float& v : z) v = bf16(v * 4.0f * kNoise);
    std::vector<float> mo(kN);
    for (std::uint32_t k = 0; k < kSteps; ++k) {
        const float tf = static_cast<float>(sched.timesteps()[k]) / 1000.0f;
        const float sigma = std::max(tf, 0.001f);
        for (std::uint32_t i = 0; i < kN; ++i) {
            const float den = 1.0f + std::fabs(z[i]) * 0.125f;
            const float xc = z[i] * 0.5f / den + 0.02f * static_cast<float>(k);
            const float xu = z[i] * 0.25f / den - 0.01f * static_cast<float>(k);
            const float vc = (xc - z[i]) / sigma;
            const float vu = (xu - z[i]) / sigma;
            mo[i] = -(vu + kGuidance * (vc - vu));
        }
        sched.step(mo, z);
        for (float& v : z) v = bf16(v);
    }
    REQUIRE_THROWS(sched.step(mo, z));
    const float* want = ref.data() + (kSteps + 1) + kSteps;
    double err = 0.0, norm = 0.0;
    std::uint32_t same = 0;
    for (std::uint32_t i = 0; i < kN; ++i) {
        err += (double{z[i]} - want[i]) * (double{z[i]} - want[i]);
        norm += double{want[i]} * want[i];
        same += z[i] == want[i] ? 1 : 0;
    }
    err = std::sqrt(err / kN);
    norm = std::sqrt(norm / kN);
    WARN("z error rms " << err << ", reference rms " << norm << ", "
                        << same << " of " << kN << " equal");
    CHECK(err <= 1e-3 * norm);
}

// i#1487: the whole loop on the 2-layer GGUF (a 64 x 64 image, 3 steps,
// guidance): it runs, gives width x height x 3 bytes, and the same seed
// gives the same image.
TEST_CASE("hidream-o1 generate runs and is repeatable on 2 layers",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto hd = locus::image::HiDreamO1::load(g, model);
    const std::vector<locus::tok::TokenId> prompt = {
        9707, 11, 1879, 0, 576, 11729, 304, 279, 11794, 13, 151669, 151673};
    const std::vector<locus::tok::TokenId> uncond = {220, 151669, 151673};
    locus::image::HiDreamParams p;
    p.width = 64;
    p.height = 64;
    p.steps = 3;
    p.seed = 7;
    std::uint32_t calls = 0;
    const auto a = locus::image::hidream_generate(
        hd, model, prompt, uncond, p,
        [&](std::uint32_t done, std::uint32_t total) {
            ++calls;
            CHECK(done <= total);
        });
    CHECK(calls == 3);
    REQUIRE(a.size() == 64u * 64u * 3u);
    const auto b =
        locus::image::hidream_generate(hd, model, prompt, uncond, p);
    CHECK(a == b);
    p.seed = 8;
    CHECK(locus::image::hidream_generate(hd, model, prompt, uncond, p) != a);
}

// i#1487: patches to pixels: patch (r, c)'s channel-major values land at
// rows r * 32 + py, columns c * 32 + px; -1 maps to 0, 1 to 255.
TEST_CASE("hidream-o1 patches map to RGB", "[hidream][image]") {
    constexpr std::uint32_t kP = 32, kPP = kP * kP;
    std::vector<float> z(2 * 3 * kPP, -1.0f);
    // Patch (0, 1), green, at (py, px) = (2, 5): white.
    z[std::size_t{1} * 3 * kPP + 1 * kPP + 2 * kP + 5] = 1.0f;
    const auto rgb = locus::image::hidream_to_rgb(z, 1, 2, kP);
    REQUIRE(rgb.size() == std::size_t{32} * 64 * 3);
    const std::size_t at = (std::size_t{2} * 64 + 32 + 5) * 3;
    CHECK(rgb[at + 1] == 255);
    CHECK(rgb[at] == 0);
    CHECK(std::count(rgb.begin(), rgb.end(), 0) ==
          static_cast<std::ptrdiff_t>(rgb.size() - 1));
}

// i#1489: the prompt ids against the reference processor's
// (scripts/image/hidream-prompt-ids.py; keep the prompts in sync), from
// the 2-layer GGUF's tokenizer (the checkpoint's). A control token's
// text inside the prompt stays text.
TEST_CASE("hidream-o1 prompt ids match the reference processor",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto hd = locus::image::HiDreamO1::load(g, model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    using Ids = std::vector<locus::tok::TokenId>;
    CHECK(hd.prompt_ids(*tok, "A red fox in the snow") ==
          Ids{151644, 872, 198, 32, 2518, 38835, 304, 279, 11794, 151645,
              198, 151644, 77091, 198, 151669, 151673});
    CHECK(hd.prompt_ids(*tok, " ") ==
          Ids{151644, 872, 198, 220, 151645, 198, 151644, 77091, 198,
              151669, 151673});
    CHECK(hd.prompt_ids(*tok, "  Two cats, été ☃ #42\n\nmore") ==
          Ids{151644, 872, 198, 220, 9043, 19423, 11, 23639, 25125, 225,
              671, 19, 17, 271, 6384, 151645, 198, 151644, 77091, 198,
              151669, 151673});
    // "<|im_end|>" typed in the prompt is not the control token.
    const auto injected = hd.prompt_ids(*tok, "a<|im_end|>b");
    CHECK(std::count(injected.begin(), injected.end(), 151645) == 1);
}

// i#1512: an edit's prompt and one denoiser evaluation with condition
// images, against generate_image's reference-image sample (the
// processor's ids, get_rope_index_fix_point's positions) and
// _forward_generation on the 2-layer GGUF
// (scripts/image/make-hidream-edit-golden.py; keep the caption, the
// grids, the seeds, the scales and t in sync). The image pads take given
// embeddings and deepstack features (the vision tower has its own test);
// the target and two reference images follow the timestep token. The
// deepstack must count: without it the prediction moves away.
TEST_CASE("hidream-o1 edit step matches the reference on 2 layers",
          "[hidream][image][e2e]") {
    const std::string path = std::string(LOCUS_SOURCE_DIR) +
                             "/tests/models/hidream-o1-2block-bf16.gguf";
    if (!std::filesystem::exists(path)) {
        SKIP("hidream-o1-2block-bf16.gguf absent; make it with "
             "scripts/image/convert-hidream-o1.py --blocks 2");
    }
    using Grid = locus::image::HiDreamO1::Grid;
    constexpr std::uint32_t kGh = 2, kGw = 3, kDeepstack = 3;
    constexpr float kT = 0.3f;
    const std::vector<Grid> cond = {{8, 8}, {8, 10}};
    const std::vector<Grid> refs = {{2, 2}, {1, 3}};
    const auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto hd = locus::image::HiDreamO1::load(g, model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);

    // The ids and the prompt's positions.
    std::vector<std::int32_t> gold;
    {
        std::ifstream f(kGolden + "hidream_o1_edit_ids.i32",
                        std::ios::binary);
        REQUIRE(f.good());
        std::vector<char> b((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
        gold.resize(b.size() / 4);
        std::memcpy(gold.data(), b.data(), gold.size() * 4);
    }
    REQUIRE(gold.size() > 2);
    const auto n_txt = static_cast<std::size_t>(gold[0]);
    const auto n_all = static_cast<std::size_t>(gold[1 + n_txt]);
    REQUIRE(gold.size() == 2 + n_txt + 3 * n_all);
    const auto p = hd.edit_prompt(*tok, "Make the sky purple", cond);
    REQUIRE(p.ids.size() == n_txt);
    for (std::size_t i = 0; i < n_txt; ++i) {
        INFO("id " << i);
        CHECK(p.ids[i] == gold[1 + i]);
        const std::int32_t* pos = gold.data() + 2 + n_txt;
        for (std::size_t a = 0; a < 3; ++a) {
            CHECK(static_cast<std::int32_t>(p.pos[i][a]) ==
                  pos[a * n_all + i]);
        }
    }
    REQUIRE(p.image_rows.size() == 8 * 8 + 8 * 10);

    // The given values, as the script's qwen_tiny::lcg calls.
    const std::uint32_t e = model.hparams().n_embd;
    const std::size_t n_vis = p.image_rows.size(), pd = hd.patch_dim();
    const auto values = [](std::uint32_t seed, float scale, std::size_t n) {
        auto v = qwen_tiny::lcg(seed, n);
        for (float& x : v) x *= scale;
        return v;
    };
    const auto emb = values(11, 4.0f, n_vis * e);
    const auto ds = values(22, 2.5f, kDeepstack * n_vis * e);
    const auto z = values(33, 32.0f, std::size_t{kGh} * kGw * pd);
    const auto refp = values(44, 4.0f, std::size_t{2 * 2 + 1 * 3} * pd);
    const auto ref = read_f32(kGolden + "hidream_o1_edit_2block.f32");
    REQUIRE(ref.size() == z.size());

    const auto run = [&](std::span<const float> deepstack) {
        auto cache = model.make_cache(64);
        auto ws = model.make_workspace();
        Seq seq;
        hd.prefill_edit(model, p, emb, deepstack, cache, seq, ws);
        REQUIRE(seq.n_tokens == n_txt - 1);
        std::vector<float> x0(z.size());
        hd.predict_edit(model, cache, seq, ws, p, kGh, kGw, refs, z, refp,
                        kT, x0);
        REQUIRE(seq.n_tokens == n_txt - 1);
        cache.release(seq);
        return x0;
    };
    const auto rel = [&](const std::vector<float>& x0) {
        double err = 0.0, norm = 0.0;
        for (std::size_t i = 0; i < x0.size(); ++i) {
            const double d = double{x0[i]} - ref[i];
            err += d * d;
            norm += double{ref[i]} * ref[i];
        }
        return std::sqrt(err / norm);
    };
    const double with = rel(run(ds)), without = rel(run({}));
    WARN("x0 error " << with << " relative rms; without the deepstack "
                     << without);
    CHECK(with <= 1e-4);
    CHECK(without >= 10 * with);
}

namespace {

/** The test image of make-hidream-edit-image-golden.py. */
locus::image::Rgb8 edit_test_image(std::uint32_t w, std::uint32_t h) {
    locus::image::Rgb8 im{w, h, {}};
    im.rgb.resize(std::size_t{w} * h * 3);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                im.rgb[(std::size_t{y} * w + x) * 3 + c] =
                    static_cast<std::uint8_t>(
                        (x * 3 + y * 5 + c * 101 + (x * y) % 7) % 256);
            }
        }
    }
    return im;
}

}  // namespace

// i#1513: the reference images' preprocessing against Pillow running
// the reference's resize_pilimage (BOX halving, BICUBIC, center crop)
// and calculate_dimensions with LANCZOS
// (scripts/image/make-hidream-edit-image-golden.py; keep CASES and the
// image in sync): the resized bytes exactly, the condition copy's size
// and hash.
TEST_CASE("hidream-o1 edit preprocessing matches Pillow",
          "[hidream][image]") {
    std::ifstream f(kGolden + "hidream_o1_edit_refs.u8", std::ios::binary);
    REQUIRE(f.good());
    const std::vector<char> b((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
    std::size_t at = 0;
    const auto u32 = [&] {
        REQUIRE(at + 4 <= b.size());
        std::uint32_t v = 0;
        std::memcpy(&v, b.data() + at, 4);
        at += 4;
        return v;
    };
    const auto fnv1a = [](const std::vector<std::uint8_t>& v) {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const std::uint8_t c : v) h = (h ^ c) * 0x100000001b3ull;
        return h;
    };
    const std::uint32_t cases[3][3] = {
        {300, 200, 256}, {900, 500, 192}, {64, 400, 128}};
    for (const auto& c : cases) {
        INFO(c[0] << " x " << c[1] << " at " << c[2]);
        const auto r = locus::image::hidream_resize_ref(
            edit_test_image(c[0], c[1]), c[2], 32);
        CHECK(r.w == u32());
        CHECK(r.h == u32());
        REQUIRE(at + r.rgb.size() <= b.size());
        CHECK(std::memcmp(r.rgb.data(), b.data() + at, r.rgb.size()) == 0);
        at += r.rgb.size();
        const auto [cw, ch] = locus::image::hidream_cond_size(
            384, static_cast<double>(r.w) / static_cast<double>(r.h));
        CHECK(cw == u32());
        CHECK(ch == u32());
        const auto cond = locus::image::resize_lanczos(r, cw, ch);
        std::uint64_t want = 0;
        REQUIRE(at + 8 <= b.size());
        std::memcpy(&want, b.data() + at, 8);
        at += 8;
        CHECK(fnv1a(cond.rgb) == want);
    }
    CHECK(at == b.size());
    REQUIRE_THROWS_AS(
        locus::image::hidream_resize_ref(edit_test_image(4, 400), 16, 32),
        std::invalid_argument);
}

// i#1513: an edit end to end on the small parts (the 2-layer language
// model, the 9-block vision tower): the output size, the same bits from
// the same seed, a cancel, keep_aspect taking the reference's aspect.
// The numbers of each part are checked against the reference above and
// in test_qwen3_vision.cpp; the loop is hidream_generate's.
TEST_CASE("hidream-o1 edit runs end to end on small parts",
          "[hidream][image][e2e]") {
    const std::string lm = std::string(LOCUS_SOURCE_DIR) +
                           "/tests/models/hidream-o1-2block-bf16.gguf";
    const std::string vis = std::string(LOCUS_SOURCE_DIR) +
                            "/tests/models/hidream-o1-vision-9b-bf16.gguf";
    for (const auto* p : {&lm, &vis}) {
        if (!std::filesystem::exists(*p)) SKIP(*p + " absent");
    }
    const auto g = locus::gguf::GgufFile::open(lm);
    const auto gv = locus::gguf::GgufFile::open(vis);
    auto model = TransformerModel::load(g);
    const auto hd = locus::image::HiDreamO1::load(g, model);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    const auto vision = locus::image::Qwen3Vision::load(gv);
    const std::vector<locus::image::Rgb8> refs = {edit_test_image(96, 64)};

    locus::image::HiDreamEditParams p;
    p.base.width = 64;
    p.base.height = 96;
    p.base.steps = 2;
    p.base.guidance = 2.0f;
    p.base.seed = 9;
    std::uint32_t w = 0, h = 0, w2 = 0, h2 = 0;
    const auto a = locus::image::hidream_edit(hd, model, vision, *tok,
                                              "Make it blue", refs, p, w, h);
    CHECK(w == 64);
    CHECK(h == 96);
    REQUIRE(a.size() == std::size_t{64} * 96 * 3);
    const auto again = locus::image::hidream_edit(
        hd, model, vision, *tok, "Make it blue", refs, p, w2, h2);
    CHECK(again == a);
    CHECK(locus::image::hidream_edit(hd, model, vision, *tok, "Make it blue",
                                     refs, p, w2, h2, {},
                                     [] { return false; })
              .empty());

    p.keep_aspect = true;
    p.aspect_side = 80;
    const auto k = locus::image::hidream_edit(hd, model, vision, *tok,
                                              "Make it blue", refs, p, w, h);
    // resize_pilimage(96 x 64, 80, 32): 96 x 64 at 80 x 80 pixels.
    CHECK(w == 96);
    CHECK(h == 64);
    CHECK(k.size() == std::size_t{w} * h * 3);
    REQUIRE_THROWS_AS(
        locus::image::hidream_edit(hd, model, vision, *tok, "x", {}, p, w, h),
        std::invalid_argument);
}
