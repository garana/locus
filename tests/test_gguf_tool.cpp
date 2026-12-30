#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

#include <unistd.h>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"

namespace {

/** One tensor of the synthetic file: name, dims, ggml type, bytes. */
struct T {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type;
    std::size_t nbytes;
};

/**
 * Writes a one-block GGUF shaped like gpt-oss (biases, sinks,
 * post_attention_norm, a router and MXFP4 experts) to `path`.
 */
void write_gpt_oss_like(const std::filesystem::path& path) {
    constexpr std::uint32_t kF32 = 0, kMxfp4 = 39;
    // 32 x 4 x 2 MXFP4: 8 rows of one 17-byte block each.
    const std::vector<T> ts = {
        {"token_embd.weight", {32, 8}, kF32, 32 * 8 * 4},
        {"blk.0.attn_norm.weight", {32}, kF32, 32 * 4},
        {"blk.0.attn_q.weight", {32, 32}, kF32, 32 * 32 * 4},
        {"blk.0.attn_q.bias", {32}, kF32, 32 * 4},
        {"blk.0.attn_sinks.weight", {4}, kF32, 4 * 4},
        {"blk.0.attn_output.weight", {32, 32}, kF32, 32 * 32 * 4},
        {"blk.0.attn_output.bias", {32}, kF32, 32 * 4},
        {"blk.0.post_attention_norm.weight", {32}, kF32, 32 * 4},
        {"blk.0.ffn_gate_inp.weight", {32, 2}, kF32, 32 * 2 * 4},
        {"blk.0.ffn_gate_inp.bias", {2}, kF32, 2 * 4},
        {"blk.0.ffn_gate_exps.weight", {32, 4, 2}, kMxfp4, 8 * 17},
        {"blk.0.ffn_up_exps.weight", {32, 4, 2}, kMxfp4, 8 * 17},
        {"blk.0.ffn_down_exps.weight", {32, 4, 2}, kMxfp4, 8 * 17},
        {"blk.0.ffn_down_exps.bias", {32, 2}, kF32, 32 * 2 * 4},
        {"output_norm.weight", {32}, kF32, 32 * 4},
    };
    GgufBuilder b;
    b.header(ts.size(), 1).kv_string("general.architecture", "gpt-oss");
    std::uint64_t off = 0;
    std::vector<std::uint64_t> offs;
    for (const T& t : ts) {
        b.tensor(t.name, t.dims, t.type, off);
        offs.push_back(off);
        off += (t.nbytes + 31) / 32 * 32;
    }
    b.pad();
    for (std::size_t i = 0; i < ts.size(); ++i) {
        b.zeros(ts[i].nbytes).pad();
    }
    std::ofstream f(path, std::ios::binary);
    const auto bytes = b.bytes();
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

/** @returns The stdout of `cmd`. */
std::string run(const std::string& cmd) {
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    REQUIRE(p != nullptr);
    std::array<char, 4096> buf{};
    std::size_t n = 0;
    while ((n = std::fread(buf.data(), 1, buf.size(), p)) > 0) {
        out.append(buf.data(), n);
    }
    REQUIRE(pclose(p) == 0);
    return out;
}

}  // namespace

TEST_CASE("locus-gguf mermaid names every type and wires biases apart",
          "[gguf][cli]") {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("locus-gguf-tool-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const auto path = dir / "gpt-oss-like.gguf";
    write_gpt_oss_like(path);
    const std::string out = run(std::string("'") + LOCUS_GGUF_BIN +
                                "' '" + path.string() + "' mermaid");
    std::filesystem::remove_all(dir);
    INFO(out);

    // Every type has its name: MXFP4 was "?" before.
    CHECK(out.find("| MXFP4 |") != std::string::npos);
    CHECK(out.find("| ? |") == std::string::npos);

    // Node ids by block-tensor suffix.
    std::map<std::string, std::string> id;
    const std::regex node(R"((n\d+)\["([a-z_.]+)<br/>)");
    for (std::sregex_iterator it(out.begin(), out.end(), node), end;
         it != end; ++it) {
        id[(*it)[2]] = (*it)[1];
    }
    auto has = [&](const std::string& a, const char* arrow,
                   const std::string& b) {
        return out.find(id.at(a) + " " + arrow + " " + id.at(b) + "\n") !=
               std::string::npos;
    };
    CHECK(has("attn_norm.weight", "-->", "attn_q.weight"));
    CHECK(has("attn_q.weight", "-->", "attn_output.weight"));
    CHECK(has("attn_output.weight", "-->", "post_attention_norm.weight"));
    CHECK(has("post_attention_norm.weight", "-->", "ffn_gate_inp.weight"));
    CHECK(has("ffn_gate_inp.weight", "-->", "ffn_gate_exps.weight"));
    CHECK(has("ffn_up_exps.weight", "-->", "ffn_down_exps.weight"));
    CHECK(has("attn_q.weight", "-.-", "attn_q.bias"));
    CHECK(has("attn_output.weight", "-.-", "attn_output.bias"));
    CHECK(has("ffn_down_exps.weight", "-.-", "ffn_down_exps.bias"));
    CHECK(has("attn_sinks.weight", "-.-", "attn_output.weight"));
    // No solid arrow starts or ends at a bias.
    for (const auto& [suf, n] : id) {
        if (suf.ends_with(".bias")) {
            CHECK(out.find("--> " + n + "\n") == std::string::npos);
            CHECK(out.find(n + " -->") == std::string::npos);
        }
    }
}
