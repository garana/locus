// i#1687: the device-local KV mirror on a split_memory (discrete) GPU.
// Every case SKIPs where no mirror is made (unified memory: Apple, V3D,
// llvmpipe), so only a discrete GPU runs them.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/model/transformer_vulkan.hpp"

namespace lb = locus::backend;

namespace {

std::string model_path() {
    return std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
}

/** Greedy tokens and every step's logits from `prompt` on cache c. */
struct Run {
    std::vector<int> tokens;
    std::vector<float> logits;
};

/** Feeds `feed` then `extra` greedy tokens through vulkan_forward. */
void decode(locus::model::TransformerModel& m, locus::kv::PagedKvCache& c,
            locus::kv::PagedKvCache::Seq& s, std::vector<int> feed,
            int extra, Run& r) {
    std::vector<float> logits(m.hparams().n_vocab);
    int next = feed.front();
    for (std::size_t i = 0; i < feed.size() + extra; ++i) {
        const int tok = i < feed.size() ? feed[i] : next;
        REQUIRE(c.ensure_capacity(s, s.n_tokens + 1));
        REQUIRE(lb::vulkan_forward(m, tok, c, s, logits));
        r.logits.insert(r.logits.end(), logits.begin(), logits.end());
        next = static_cast<int>(std::max_element(logits.begin(),
                                                 logits.end()) -
                                logits.begin());
        r.tokens.push_back(next);
    }
}

/** RAII LOCUS_VK_KV_MIRROR=0 for the pools made in its scope. */
struct NoMirror {
    NoMirror() { ::setenv("LOCUS_VK_KV_MIRROR", "0", 1); }
    ~NoMirror() { ::unsetenv("LOCUS_VK_KV_MIRROR"); }
};

}  // namespace

TEST_CASE("vulkan kv mirror pulls and pushes byte ranges",
          "[vulkan][kv-mirror]") {
    if (!lb::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    constexpr std::size_t kFloats = 4096;
    float* pool = lb::vulkan_alloc_kv(kFloats);
    REQUIRE(pool != nullptr);
    if (!lb::vulkan_kv_mirrored(pool)) {
        lb::vulkan_free_kv(pool);
        SKIP("no device-local mirror (unified memory)");
    }
    const lb::VulkanKvStats before = lb::vulkan_kv_stats();
    for (std::size_t i = 0; i < kFloats; ++i) {
        pool[i] = static_cast<float>(i) * 0.25f - 3.0f;
    }
    // Two ranges up, the host copy wiped, the same ranges back.
    const std::size_t off[] = {64, 8192};
    const std::size_t len[] = {1024, 4096};
    lb::vulkan_kv_push(pool, off, len, 2);
    std::vector<float> want(pool, pool + kFloats);
    std::memset(pool, 0, kFloats * 4);
    lb::vulkan_kv_pull(pool, off, len, 2);
    for (int r = 0; r < 2; ++r) {
        for (std::size_t b = off[r]; b < off[r] + len[r]; b += 4) {
            REQUIRE(pool[b / 4] == want[b / 4]);
        }
    }
    // Bytes outside the ranges stay as the host left them.
    CHECK(pool[0] == 0.0f);
    const lb::VulkanKvStats after = lb::vulkan_kv_stats();
    CHECK(after.pulls == before.pulls + 1);
    CHECK(after.pushes == before.pushes + 1);
    CHECK(after.bytes == before.bytes + 2 * (1024 + 4096));
    // A range past the pool throws, with nothing copied.
    const std::size_t bad_off = kFloats * 4 - 4, bad_len = 8;
    REQUIRE_THROWS_AS(lb::vulkan_kv_pull(pool, &bad_off, &bad_len, 1),
                      std::out_of_range);
    lb::vulkan_free_kv(pool);
}

TEST_CASE("vulkan kv mirror demotes once to the host pool",
          "[vulkan][kv-mirror]") {
    if (!lb::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    float* pool = lb::vulkan_alloc_kv(1024);
    REQUIRE(pool != nullptr);
    if (!lb::vulkan_kv_mirrored(pool)) {
        lb::vulkan_free_kv(pool);
        SKIP("no device-local mirror (unified memory)");
    }
    pool[7] = 42.0f;
    const std::size_t off = 28, len = 4;
    lb::vulkan_kv_push(pool, &off, &len, 1);
    pool[7] = 0.0f;
    const auto d0 = lb::vulkan_kv_stats().demotions;
    const std::size_t all_off = 0, all_len = 1024 * 4;
    lb::vulkan_kv_to_host(pool, &all_off, &all_len, 1);
    CHECK(pool[7] == 42.0f);  // the pulled range came back
    CHECK_FALSE(lb::vulkan_kv_mirrored(pool));
    lb::vulkan_kv_to_host(pool, &all_off, &all_len, 1);  // nothing to do
    CHECK(lb::vulkan_kv_stats().demotions == d0 + 1);
    // Copies on a demoted pool are no-ops.
    const auto p0 = lb::vulkan_kv_stats().pulls;
    lb::vulkan_kv_pull(pool, &off, &len, 1);
    CHECK(lb::vulkan_kv_stats().pulls == p0);
    lb::vulkan_free_kv(pool);
}

TEST_CASE("vulkan kv mirror decodes as the host pool does",
          "[vulkan][kv-mirror][e2e]") {
    if (!lb::vulkan_backend_usable()) {
        SKIP("no usable Vulkan device");
    }
    if (!std::filesystem::exists(model_path())) {
        SKIP("stories260K model not present");
    }
    auto g = locus::gguf::GgufFile::open(model_path());
    auto m = locus::model::TransformerModel::load(g);
    m.use_backend(*lb::find_backend("vulkan"));
    const std::vector<int> prompt = {1, 403, 407, 261, 378, 259, 270};
    // The reference: no mirror, the kernels bind the host pool.
    Run ref;
    std::vector<std::uint8_t> ref_block;
    {
        NoMirror off;
        auto c = m.make_cache();
        locus::kv::PagedKvCache::Seq s;
        decode(m, c, s, prompt, 8, ref);
        const auto* b = c.block_data(s.blocks[0]);
        ref_block.assign(b, b + c.block_bytes());
        decode(m, c, s, {ref.tokens.back()}, 7, ref);
        c.release(s);
    }
    auto c = m.make_cache();
    locus::kv::PagedKvCache::Seq s;
    Run got;
    decode(m, c, s, prompt, 8, got);
    if (!lb::vulkan_kv_mirrored(c.block_data(0))) {
        c.release(s);
        SKIP("no device-local mirror (unified memory)");
    }
    // A pulled block reads as the host pool's (a disk prefix save).
    const auto p0 = lb::vulkan_kv_stats().pulls;
    c.pull_blocks(std::span<const locus::kv::BlockId>(&s.blocks[0], 1));
    CHECK(lb::vulkan_kv_stats().pulls == p0 + 1);
    CHECK(std::memcmp(c.block_data(s.blocks[0]), ref_block.data(),
                      c.block_bytes()) == 0);
    // A block a disk load is filling (held) keeps its host bytes
    // through the demotion: the device's copy of it is older. A free
    // block, so the decode below does not read it.
    const locus::kv::BlockId held = c.geometry().n_blocks - 1;
    REQUIRE(std::find(s.blocks.begin(), s.blocks.end(), held) ==
            s.blocks.end());
    c.hold_blocks(std::span<const locus::kv::BlockId>(&held, 1), true);
    std::memset(c.block_data(held), 0x5A, c.block_bytes());
    // The CPU forward's demotion mid-sequence: the rest of the decode
    // binds the host pool, with the same rows.
    c.to_host();
    CHECK_FALSE(lb::vulkan_kv_mirrored(c.block_data(0)));
    c.hold_blocks(std::span<const locus::kv::BlockId>(&held, 1), false);
    const auto* hb = c.block_data(held);
    CHECK(std::all_of(hb, hb + c.block_bytes(),
                      [](std::uint8_t b) { return b == 0x5A; }));
    decode(m, c, s, {got.tokens.back()}, 7, got);
    c.release(s);
    REQUIRE(got.tokens.size() == ref.tokens.size());
    CHECK(got.tokens == ref.tokens);
    REQUIRE(got.logits.size() == ref.logits.size());
    for (std::size_t i = 0; i < got.logits.size(); ++i) {
        REQUIRE(got.logits[i] == ref.logits[i]);
    }
}
