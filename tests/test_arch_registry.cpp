#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/arch.hpp"
#include "gguf_builder.hpp"

using namespace locus::model;

TEST_CASE("arch registry lists and finds", "[arch]") {
    REQUIRE(archs().size() >= 2);
    REQUIRE(find_arch("llama") != nullptr);
    REQUIRE(find_arch("deepseek2") != nullptr);
    REQUIRE(find_arch("qwen2") != nullptr);
    REQUIRE(find_arch("gptneox") == nullptr);
    for (const ArchSpec& a : archs()) {
        REQUIRE(a.load_hparams != nullptr);
        REQUIRE(a.load_attention != nullptr);
        REQUIRE(a.attention != nullptr);
        REQUIRE(a.kv_dim != nullptr);
    }
}

TEST_CASE("unsupported architectures fail with a useful error",
          "[arch]") {
    GgufBuilder b;
    b.header(0, 1).kv_string("general.architecture", "gptneox");
    auto g = locus::gguf::GgufFile::parse(b.bytes());
    try {
        TransformerModel::load(g);
        FAIL("expected gguf::Error");
    } catch (const locus::gguf::Error& e) {
        const std::string msg = e.what();
        REQUIRE(msg.find("gptneox") != std::string::npos);
        REQUIRE(msg.find("llama") != std::string::npos);
        REQUIRE(msg.find("deepseek2") != std::string::npos);
    }
}

TEST_CASE("arch hooks take the model's ops (never the raw backend's)",
          "[model]") {
    // #189: TransformerModel::ops() applies use_q8k_activations; a hook
    // reading active_backend().ops would bypass it (as deepseek2's MLA,
    // glm-dsa's indexer, muse-spark and deepseek41 once did).
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(LOCUS_SOURCE_DIR) / "src/locus/model";
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() != ".cpp" &&
            e.path().extension() != ".hpp") {
            continue;
        }
        std::ifstream f(e.path());
        const std::string text((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
        INFO(e.path().filename().string());
        REQUIRE(text.find("active_backend().ops") == std::string::npos);
    }
}

// R01: 65537 heads of 65536 wrap 32 bits to a q width of 65536, which
// 64 x 65536 tensors matched; the forward then wrote GBs past ws.q.
// The load refuses the hparams before it reads a tensor.
TEST_CASE("a model whose attention widths wrap 32 bits is refused",
          "[arch]") {
    const auto fails = [](GgufBuilder& b, const char* what) {
        auto g = locus::gguf::GgufFile::parse(b.bytes());
        CHECK_THROWS_WITH(TransformerModel::load(g),
                          Catch::Matchers::ContainsSubstring(what));
    };
    {
        GgufBuilder b;
        b.header(0, 7)
            .kv_string("general.architecture", "llama")
            .kv_u32("llama.embedding_length", 64)
            .kv_u32("llama.block_count", 1)
            .kv_u32("llama.attention.head_count", 65537)
            .kv_u32("llama.attention.head_count_kv", 65537)
            .kv_u32("llama.attention.key_length", 65536)
            .kv_u32("llama.context_length", 16);
        fails(b, "head_count x head_dim");
    }
    {
        // deepseek2: a rope part past the key length underflowed
        // qk_nope_dim to about 2^32.
        GgufBuilder b;
        b.header(0, 10)
            .kv_string("general.architecture", "deepseek2")
            .kv_u32("deepseek2.embedding_length", 64)
            .kv_u32("deepseek2.block_count", 1)
            .kv_u32("deepseek2.attention.head_count", 4)
            .kv_u32("deepseek2.context_length", 16)
            .kv_u32("deepseek2.attention.kv_lora_rank", 32)
            .kv_u32("deepseek2.rope.dimension_count", 128)
            .kv_u32("deepseek2.attention.key_length", 64)
            .kv_u32("deepseek2.attention.value_length", 64)
            .kv_u32("deepseek2.expert_count", 0);
        fails(b, "past the key length");
    }
}
