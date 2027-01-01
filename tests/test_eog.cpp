// i#1955: the EOG set (the ids that end generation), as llama.cpp's
// llama-vocab.cpp 3592-3729 at 6ea86e8416.

#include <filesystem>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/tok/eog.hpp"
#include "locus/tok/tokenizer.hpp"

using locus::tok::EogInput;
using locus::tok::eog_ids;
using locus::tok::TokenId;
using V = std::vector<TokenId>;

namespace {

constexpr std::int32_t kNormal = 1;
constexpr std::int32_t kControl = 3;

EogInput vocab(std::vector<std::string> tokens, TokenId eos = -1) {
    EogInput in;
    in.tokens = std::move(tokens);
    in.types.assign(in.tokens.size(), kNormal);
    in.eos = eos;
    return in;
}

}  // namespace

TEST_CASE("eog: the EOS and the eot and eom ids", "[tok]") {
    auto in = vocab({"a", "b", "c", "d"}, 1);
    CHECK(eog_ids(in) == V{1});
    in.eot = 3;
    in.eom = 0;
    CHECK(eog_ids(in) == V{0, 1, 3});
    in.eos = -1;  // no EOS
    in.eot = 9;   // out of range: left out
    CHECK(eog_ids(in) == V{0});
}

TEST_CASE("eog: the end names", "[tok]") {
    const auto in = vocab({"<|im_end|>", "x", "<|endoftext|>",
                           "<end_of_turn>", "<|eot_id|>", "<turn|>",
                           "<|end_of_text|>", "[EOS]", "im_end"},
                          1);
    CHECK(eog_ids(in) == V{0, 1, 2, 3, 4, 5, 6, 7});
}

TEST_CASE("eog: </s> only as a control token", "[tok]") {
    auto in = vocab({"a", "</s>", "b"});
    CHECK(eog_ids(in).empty());
    in.types[1] = kControl;
    CHECK(eog_ids(in) == V{1});
}

TEST_CASE("eog: the flint names only for the flint pre", "[tok]") {
    auto in = vocab({"<|user|>", "<|observation|>", "x"}, 2);
    CHECK(eog_ids(in) == V{2});
    in.pre = "flint";
    CHECK(eog_ids(in) == V{0, 1, 2});
}

TEST_CASE("eog: one FIM id per kind from its key or its names", "[tok]") {
    // With no key, the first name of each list (pad, repo, file_sep)
    // that the vocab holds, in list order.
    auto in = vocab({"<fim_pad>", "<|fim_pad|>", "<reponame>",
                     "<|repo_name|>", "<|file_sep|>", "<PAD>", "x"});
    CHECK(eog_ids(in) == V{1, 3, 4});
    // A key in range wins over the names; one out of range is left out.
    in.fim_pad = 6;
    in.fim_rep = 99;
    in.fim_sep = 5;
    CHECK(eog_ids(in) == V{3, 5, 6});
}

TEST_CASE("eog: a name held by two ids maps to the last one", "[tok]") {
    const auto in = vocab({"<|im_end|>", "x", "<|im_end|>"});
    CHECK(eog_ids(in) == V{2});
}

TEST_CASE("eog: <|end|> leaves the set on gpt-oss and solar-open vocabs",
          "[tok]") {
    // Alone, <|end|> ends generation.
    CHECK(eog_ids(vocab({"<|end|>", "x"})) == V{0});
    // gpt-oss: <|return|> and <|call|>.
    CHECK(eog_ids(vocab({"<|end|>", "<|return|>", "<|call|>"})) ==
          V{1, 2});
    // solar-open: <|calls|> and <|flush|>.
    CHECK(eog_ids(vocab({"<|end|>", "<|calls|>", "<|flush|>"})) == V{1, 2});
    // Only one of the pair: <|end|> stays.
    CHECK(eog_ids(vocab({"<|end|>", "<|return|>"})) == V{0, 1});
    // Also when <|end|> is there as the eot key.
    auto in = vocab({"<|end|>", "<|return|>", "<|call|>"});
    in.eot = 0;
    CHECK(eog_ids(in) == V{1, 2});
}

TEST_CASE("eog: a tokenizer with no set stops at its EOS", "[tok]") {
    locus::tok::SpmTokenizer::Config cfg;
    cfg.tokens = {"<unk>", "<s>", "</s>", "a"};
    cfg.scores = {0, 0, 0, 0};
    cfg.types = {2, 3, 3, 1};
    locus::tok::SpmTokenizer t(cfg);
    CHECK(t.is_eog(2));
    CHECK_FALSE(t.is_eog(3));
    CHECK(t.eog_ids() == V{2});
    t.set_eog_ids({3, 2, 3});
    CHECK(t.is_eog(3));
    CHECK(t.eog_ids() == V{2, 3});
}

// The sets of the test GGUFs, from llama.cpp's rules at 6ea86e8416 (its
// load log "printing all EOG tokens" gives the same ids).
TEST_CASE("eog: the test GGUFs give llama.cpp's set", "[tok][e2e]") {
    struct Row {
        const char* file;
        V want;
    };
    const std::vector<Row> rows = {
        {"gpt-oss-safeguard-20b.MXFP4.gguf", {199999, 200002, 200012}},
        {"llama-3.2-1b-q8_0.gguf", {128001, 128008, 128009}},
        {"qwen2.5-0.5b-instruct-q8_0.gguf",
         {151643, 151645, 151662, 151663, 151664}},
        {"Qwen1.5-MoE-A2.7B.Q4_K_M.gguf", {151643, 151645}},
        {"dbrx-instruct-16x12b-iq2_xxs.gguf", {100257, 100279}},
        {"moonlight-16b-a3b-q4_k_m.gguf", {163585, 163586, 163838}},
        {"granite-guardian-3.1-2b-q8_0.gguf", {0, 4, 18}},
        {"deepseek-v2-lite-q4_k_m.gguf", {100001}},
        {"tinyllama-1.1b-q8_0.gguf", {2}},
        {"soprano-80m-vocab.gguf", {3}},
    };
    std::size_t ran = 0;
    for (const Row& r : rows) {
        const std::string path =
            std::string(LOCUS_SOURCE_DIR) + "/tests/models/" + r.file;
        if (!std::filesystem::exists(path)) {
            continue;
        }
        INFO(r.file);
        const auto g = locus::gguf::GgufFile::open(path);
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        CHECK(tok->eog_ids() == r.want);
        ++ran;
    }
    if (ran == 0) {
        SKIP("no test GGUF present");
    }
}
