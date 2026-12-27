#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "catch_amalgamated.hpp"
#include "backend_cli.hpp"
#include "locus/backend/variants.hpp"

TEST_CASE("the ctx flag caps the KV pool from the command line",
          "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--ctx", "1024",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.ctx == 1024);
    REQUIRE(a.positional ==
            std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--ctx=64",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.ctx == 64);

    std::array<const char*, 2> argv3 = {"prog", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()),
        const_cast<char**>(argv3.data()));
    REQUIRE(c.ctx == 0);  // default: model-derived pool
}

// i#1748: --prefix-cache-scope takes identity (the default) or global;
// anything else is an error; --no-prompt-cache turns the RAM cache off.
TEST_CASE("the prefix-cache-scope and no-prompt-cache flags parse",
          "[cli]") {
    const auto parse = [](std::vector<const char*> v) {
        return locus_tools::parse_backend_args(
            static_cast<int>(v.size()), const_cast<char**>(v.data()));
    };
    const auto d = parse({"prog", "m.gguf"});
    CHECK(d.prefix_cache_scope == "identity");
    CHECK_FALSE(d.no_prompt_cache);
    CHECK(locus_tools::prefix_cache_error(d).empty());
    const auto g = parse({"prog", "--prefix-cache-scope", "global",
                          "--no-prompt-cache", "m.gguf"});
    CHECK(g.prefix_cache_scope == "global");
    CHECK(g.no_prompt_cache);
    CHECK(g.error.empty());
    CHECK(locus_tools::prefix_cache_error(g).empty());
    const auto e = parse({"prog", "--prefix-cache-scope=everyone", "m.gguf"});
    CHECK(locus_tools::prefix_cache_error(e).find("identity or global") !=
          std::string::npos);
}

TEST_CASE("the image-decoder flag takes the VQ-16 decoder path", "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--image-decoder",
                                        "vq.gguf", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.image_decoder == "vq.gguf");
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--image-decoder=v2.gguf",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.image_decoder == "v2.gguf");
    REQUIRE(b.positional == std::vector<std::string>{"m.gguf"});
}

TEST_CASE("the lora-dir flag takes the FLUX LoRA directory", "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--lora-dir", "loras",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()), const_cast<char**>(argv1.data()));
    REQUIRE(a.lora_dir == "loras");
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--lora-dir=l2", "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()), const_cast<char**>(argv2.data()));
    REQUIRE(b.lora_dir == "l2");
}

TEST_CASE("the embedding-model flag takes the embedding GGUF path",
          "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--embedding-model",
                                        "bge.gguf", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()), const_cast<char**>(argv1.data()));
    REQUIRE(a.embedding_model == "bge.gguf");
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--embedding-model=e.gguf",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()), const_cast<char**>(argv2.data()));
    REQUIRE(b.embedding_model == "e.gguf");

    std::array<const char*, 4> argv3 = {"prog", "--rerank-model", "rr.gguf",
                                        "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()), const_cast<char**>(argv3.data()));
    REQUIRE(c.rerank_model == "rr.gguf");
    REQUIRE(c.positional == std::vector<std::string>{"m.gguf"});
    std::array<const char*, 3> argv4 = {"prog", "--rerank-model=r2.gguf",
                                        "m.gguf"};
    auto d = locus_tools::parse_backend_args(
        static_cast<int>(argv4.size()), const_cast<char**>(argv4.data()));
    REQUIRE(d.rerank_model == "r2.gguf");
}

TEST_CASE("the guard flags set the guard model and its categories",
          "[cli]") {
    std::array<const char*, 6> argv1 = {"prog", "--guard-model", "lg.gguf",
                                        "--guard-categories", "S1,,S9",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()), const_cast<char**>(argv1.data()));
    CHECK(a.guard_model == "lg.gguf");
    CHECK(a.guard_categories == std::vector<std::string>{"S1", "S9"});
    CHECK(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 4> argv2 = {"prog", "--guard-model=g.gguf",
                                        "--guard-categories=S10", "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()), const_cast<char**>(argv2.data()));
    CHECK(b.guard_model == "g.gguf");
    CHECK(b.guard_categories == std::vector<std::string>{"S10"});

    // --guard repeats, in order; locus-server parses each value.
    std::array<const char*, 5> argv3 = {
        "prog", "--guard", "kind=llama-guard,model=a.gguf",
        "--guard=kind=llama-guard,model=b.gguf,labels=S1", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()), const_cast<char**>(argv3.data()));
    CHECK(c.guards == std::vector<std::string>{
                          "kind=llama-guard,model=a.gguf",
                          "kind=llama-guard,model=b.gguf,labels=S1"});
    CHECK(c.positional == std::vector<std::string>{"m.gguf"});
}

// i#1791: --trust-caller-from repeats; an empty value is refused, as it
// would trust every request that has no credential.
TEST_CASE("the trust-caller-from flag refuses an empty identity", "[cli]") {
    std::array<const char*, 5> argv1 = {"prog", "--trust-caller-from",
                                        "user:1", "--trust-caller-from=r",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()), const_cast<char**>(argv1.data()));
    CHECK(a.error.empty());
    CHECK(a.trust_caller_from == std::vector<std::string>{"user:1", "r"});
    std::array<const char*, 3> argv2 = {"prog", "--trust-caller-from=",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()), const_cast<char**>(argv2.data()));
    CHECK(b.trust_caller_from.empty());
    CHECK(b.error.find("non-empty") != std::string::npos);
}

TEST_CASE("the audio-max-tokens flag sets the speech token cap", "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--audio-max-tokens",
                                        "350", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.audio_max_tokens == 350);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--audio-max-tokens=70",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.audio_max_tokens == 70);

    std::array<const char*, 2> argv3 = {"prog", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()),
        const_cast<char**>(argv3.data()));
    REQUIRE(c.audio_max_tokens == 0);  // default: the server's 1024
}

TEST_CASE("the max-embedding-tokens flag sets the embedding token cap",
          "[cli]") {
    const auto parse = [](std::vector<const char*> argv) {
        return locus_tools::parse_backend_args(
            static_cast<int>(argv.size()), const_cast<char**>(argv.data()));
    };
    CHECK(parse({"prog", "--max-embedding-tokens", "4096", "m.gguf"})
              .max_embedding_tokens == 4096);
    CHECK(parse({"prog", "--max-embedding-tokens=0", "m.gguf"})
              .max_embedding_tokens == 0);  // no cap
    CHECK(parse({"prog", "m.gguf"}).max_embedding_tokens ==
          UINT32_MAX);  // not given: the server's 65536
    const auto bad = parse({"prog", "--max-embedding-tokens=-1", "m.gguf"});
    CHECK(bad.bad_number_flag == "--max-embedding-tokens");
}

TEST_CASE("the host flag sets the server's listen address", "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--host", "127.0.0.1",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.host == "127.0.0.1");
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--host=::1", "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.host == "::1");

    std::array<const char*, 2> argv3 = {"prog", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()),
        const_cast<char**>(argv3.data()));
    REQUIRE(c.host == "127.0.0.1");  // loopback unless asked (i#625 F7)
}

TEST_CASE("the sse-keepalive flag sets the stream keepalive", "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--sse-keepalive", "30",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.sse_keepalive == 30);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--sse-keepalive=0",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.sse_keepalive == 0);  // off

    std::array<const char*, 2> argv3 = {"prog", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()),
        const_cast<char**>(argv3.data()));
    REQUIRE(c.sse_keepalive == 15);
}

// i#994: IDLE[,INTVL,COUNT]; a bad value changes nothing.
TEST_CASE("the tcp-keepalive flag sets the client socket keepalive",
          "[cli]") {
    int idle = 30, intvl = 10, count = 3;
    CHECK(locus_tools::parse_tcp_keepalive("60", idle, intvl, count));
    CHECK((idle == 60 && intvl == 10 && count == 3));
    CHECK(locus_tools::parse_tcp_keepalive("20,5,4", idle, intvl, count));
    CHECK((idle == 20 && intvl == 5 && count == 4));
    CHECK(locus_tools::parse_tcp_keepalive("0", idle, intvl, count));
    CHECK(idle == 0);  // off
    for (const char* bad : {"", "x", "-1", "10,5", "10,5,3,1", "10,0,3",
                            "10,5,0", "10,5,101", "86401", "10,,3"}) {
        INFO(bad);
        int i2 = 30, v2 = 10, c2 = 3;
        CHECK_FALSE(locus_tools::parse_tcp_keepalive(bad, i2, v2, c2));
        CHECK((i2 == 30 && v2 == 10 && c2 == 3));
    }

    std::array<const char*, 4> argv1 = {"prog", "--tcp-keepalive",
                                        "45,15,2", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    CHECK(a.bad_number_flag.empty());
    CHECK((a.tcp_keepalive_idle == 45 && a.tcp_keepalive_intvl == 15 &&
           a.tcp_keepalive_count == 2));
    std::array<const char*, 4> argv2 = {"prog", "--tcp-keepalive", "1,2",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    CHECK(b.bad_number_flag == "--tcp-keepalive");
    CHECK(b.bad_number_value == "1,2");
    std::array<const char*, 2> argv3 = {"prog", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()),
        const_cast<char**>(argv3.data()));
    CHECK((c.tcp_keepalive_idle == 30 && c.tcp_keepalive_intvl == 10 &&
           c.tcp_keepalive_count == 3));
}

TEST_CASE("the chat-template flag names a template", "[cli]") {
    std::array<const char*, 4> argv1 = {"prog", "--chat-template",
                                        "llama2-sys-strip", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()), const_cast<char**>(argv1.data()));
    REQUIRE(a.chat_template == "llama2-sys-strip");
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});
    std::array<const char*, 3> argv2 = {"prog", "--chat-template=chatml",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()), const_cast<char**>(argv2.data()));
    REQUIRE(b.chat_template == "chatml");
    std::array<const char*, 2> argv3 = {"prog", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()), const_cast<char**>(argv3.data()));
    REQUIRE(c.chat_template.empty());  // the GGUF's template
}

TEST_CASE("the max-tokens flag sets the output token cap", "[cli]") {
    std::array<const char*, 5> argv1 = {"prog", "--max-tokens", "8192",
                                        "--audio-max-tokens=70", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.max_tokens == 8192);
    REQUIRE(a.audio_max_tokens == 70);  // a different flag
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 3> argv2 = {"prog", "--max-tokens=16",
                                        "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.max_tokens == 16);
    REQUIRE(b.audio_max_tokens == 0);

    std::array<const char*, 3> argv3 = {"prog", "--max-tokens=-1",
                                        "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv3.size()),
        const_cast<char**>(argv3.data()));
    REQUIRE(c.bad_number_flag == "--max-tokens");
}

// i#176: these flags used atol + a uint32_t cast, so "-1" wrapped to
// 4294967295 (no audio cap, a huge KV pool) instead of failing.
TEST_CASE("numeric flags reject negative and huge and junk values",
          "[cli]") {
    for (const char* flag : {"--ctx", "--concurrent",
                             "--audio-max-tokens"}) {
        for (const char* v : {"-1", "4294967297", "12abc", ""}) {
            INFO(flag << " '" << v << "'");
            std::array<const char*, 4> sep = {"prog", flag, v, "m.gguf"};
            auto a = locus_tools::parse_backend_args(
                static_cast<int>(sep.size()),
                const_cast<char**>(sep.data()));
            REQUIRE(a.bad_number_flag == flag);
            REQUIRE(a.bad_number_value == v);

            const std::string eq = std::string(flag) + "=" + v;
            std::array<const char*, 3> joined = {"prog", eq.c_str(),
                                                 "m.gguf"};
            auto b = locus_tools::parse_backend_args(
                static_cast<int>(joined.size()),
                const_cast<char**>(joined.data()));
            REQUIRE(b.bad_number_flag == flag);
            REQUIRE(b.bad_number_value == v);
        }
    }
    // The first bad flag is reported; valid flags still parse.
    std::array<const char*, 6> argv = {"prog", "--ctx",   "64",
                                       "--concurrent=-2",
                                       "--audio-max-tokens=x", "m.gguf"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(argv.size()), const_cast<char**>(argv.data()));
    REQUIRE(c.ctx == 64);
    REQUIRE(c.bad_number_flag == "--concurrent");
    REQUIRE(c.bad_number_value == "-2");
    REQUIRE(c.positional == std::vector<std::string>{"m.gguf"});
}

TEST_CASE("the kv-type flag picks the KV cache precision", "[cli]") {
    using locus::kv::KvType;
    auto parse = [](std::vector<const char*> argv) {
        return locus_tools::parse_backend_args(
            static_cast<int>(argv.size()), const_cast<char**>(argv.data()));
    };
    auto a = parse({"prog", "m.gguf"});
    REQUIRE(a.kv_type_ok);
    REQUIRE(a.kv_type == KvType::kF32);
    // Without the flag the tools take default_kv_type() of the backend
    // they picked (i#1245, i#1400): f16 on Metal from Apple family 8,
    // f32 below it; f16 on neon for a model whose attention reads f16
    // rows (i#1365); f32 elsewhere.
    REQUIRE_FALSE(a.kv_type_set);
    REQUIRE(locus_tools::default_kv_type("metal", 9) == KvType::kF16);
    REQUIRE(locus_tools::default_kv_type("metal", 8) == KvType::kF16);
    REQUIRE(locus_tools::default_kv_type("metal", 7) == KvType::kF32);
    REQUIRE(locus_tools::default_kv_type("vulkan", 9) == KvType::kF32);
    REQUIRE(locus_tools::default_kv_type("neon", 0) == KvType::kF32);
    REQUIRE(locus_tools::default_kv_type("neon", 0, true) == KvType::kF16);
    REQUIRE(locus_tools::default_kv_type("vulkan", 0, true) ==
            KvType::kF32);
    REQUIRE(locus_tools::default_kv_type("avx2", 0, true) == KvType::kF32);
    auto b = parse({"prog", "--kv-type", "f16", "m.gguf"});
    REQUIRE(b.kv_type_ok);
    REQUIRE(b.kv_type_set);
    REQUIRE(b.kv_type == KvType::kF16);
    REQUIRE(b.positional == std::vector<std::string>{"m.gguf"});
    REQUIRE(parse({"prog", "--kv-type=q8"}).kv_type == KvType::kQ8);
    REQUIRE(parse({"prog", "--kv-type=q4"}).kv_type == KvType::kQ4);
    REQUIRE(parse({"prog", "--kv-type=f32"}).kv_type == KvType::kF32);
    auto bad = parse({"prog", "--kv-type", "bf16", "m.gguf"});
    REQUIRE_FALSE(bad.kv_type_ok);
    REQUIRE(bad.kv_type_name == "bf16");
    REQUIRE(bad.positional == std::vector<std::string>{"m.gguf"});
}

TEST_CASE("list flags parse and don't consume the model path",
          "[cli]") {
    std::array<const char*, 3> a1 = {"prog", "--quants", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(a1.size()),
        const_cast<char**>(a1.data()));
    REQUIRE(a.list_quants);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 2> a2 = {"prog", "--tokenizers"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(a2.size()),
        const_cast<char**>(a2.data()));
    REQUIRE(b.list_tokenizers);

    std::array<const char*, 2> a3 = {"prog", "--capabilities"};
    auto c = locus_tools::parse_backend_args(
        static_cast<int>(a3.size()),
        const_cast<char**>(a3.data()));
    REQUIRE(c.list_capabilities);
}

TEST_CASE("backend list includes compiled-out variants with a reason",
          "[cli]") {
    // Every canonical backend name resolves to either a real registry
    // entry or a clear "not built" reason -- the operator sees all of
    // them. (find_backend is null for a variant not built here.)
    for (const char* n : {"scalar", "neon", "sse4", "avx2", "vulkan",
                          "cuda"}) {
        const auto* b = locus::backend::find_backend(n);
        const std::string reason =
            locus_tools::backend_unavail_reason(n);
        // A missing variant must have a non-empty reason to show.
        if (b == nullptr) {
            REQUIRE_FALSE(reason.empty());
        }
    }
}

TEST_CASE("public_model_id exposes the basename (not the path)",
          "[cli]") {
    REQUIRE(locus_tools::public_model_id(
                "/srv/models/llama-3.gguf") == "llama-3.gguf");
    REQUIRE(locus_tools::public_model_id("model.gguf") ==
            "model.gguf");
    REQUIRE(locus_tools::public_model_id(
                "/home/alice/secret/path/q4.gguf") == "q4.gguf");
    // Never leaks a directory component.
    REQUIRE(locus_tools::public_model_id("/srv/models/x.gguf")
                .find('/') == std::string::npos);
    // Degenerate input (trailing separator) falls back to a stable
    // id rather than an empty model name.
    REQUIRE(locus_tools::public_model_id("/tmp/dir/") == "locus");
}

TEST_CASE("the timing and warmup flags parse", "[cli]") {
    std::array<const char*, 5> argv1 = {"prog", "--timing", "m.gguf",
                                        "--warmup", "hi"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.timing);
    REQUIRE(a.warmup);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf", "hi"});

    std::array<const char*, 2> argv2 = {"prog", "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE_FALSE(b.timing);
    REQUIRE_FALSE(b.warmup);
}

TEST_CASE("the prefill-f16 flag parses", "[cli]") {
    std::array<const char*, 3> argv1 = {"prog", "--prefill-f16",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.prefill_f16);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 2> argv2 = {"prog", "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE_FALSE(b.prefill_f16);  // off by default: exact f32
}

TEST_CASE("locus-run starts without a Vulkan device", "[cli]") {
    // Tools set backend options at startup (vulkan_set_prefill_f16);
    // with no Vulkan driver visible that must not touch the device:
    // a CPU run works, and --prefill-f16 only warns.
    const std::string model =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    for (const char* flag : {"", "--prefill-f16 "}) {
        const std::string cmd =
            std::string("VK_ICD_FILENAMES=/nonexistent.json "
                        "VK_DRIVER_FILES=/nonexistent.json '") +
            LOCUS_RUN_BIN + "' " + flag + "--backend scalar '" + model +
            "' 'Once upon' 4 >/dev/null 2>&1";
        INFO(cmd);
        REQUIRE(std::system(cmd.c_str()) == 0);
    }
}

TEST_CASE("LOCUS_VK_TRACE prints each Vulkan forward step", "[cli][vulkan]") {
    // i#682: a step line names the path, batch size and kernels, and a
    // sequence line hashes the output; a lone request takes the multi
    // path in batch-invariant mode and the single path out of it.
    const std::string model =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    if (!locus::backend::vulkan_backend_usable()) {
        SKIP("no Vulkan device");
    }
    const auto log = std::filesystem::temp_directory_path() /
                     ("locus_vk_trace_" + std::to_string(::getpid()));
    for (const auto& [mode, path] :
         {std::pair{"1", "vk-trace: multi n=1 inv=1 "},
          std::pair{"0", "vk-trace: single n=1 inv=0 "}}) {
        const std::string cmd =
            std::string("LOCUS_VK_TRACE=1 LOCUS_VK_BATCH_INVARIANT=") +
            mode + " '" + LOCUS_RUN_BIN + "' --backend vulkan '" + model +
            "' 'Once upon' 4 >/dev/null 2>'" + log.string() + "'";
        INFO(cmd);
        REQUIRE(std::system(cmd.c_str()) == 0);
        std::ifstream in(log);
        const std::string text((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
        INFO(text);
        CHECK(text.find("vk-trace: prefill n=") != std::string::npos);
        CHECK(text.find(path) != std::string::npos);
        CHECK(text.find("kernels=") != std::string::npos);
        CHECK(text.find(" out=") != std::string::npos);
    }
    std::filesystem::remove(log);
}

TEST_CASE("locus-run exits 2 on a negative numeric flag", "[cli]") {
    // The check runs before the model loads, so no model is needed.
    const std::string cmd = std::string("'") + LOCUS_RUN_BIN +
                            "' --ctx -1 missing.gguf 'x' >/dev/null 2>&1";
    INFO(cmd);
    const int rc = std::system(cmd.c_str());
    REQUIRE(WIFEXITED(rc));
    REQUIRE(WEXITSTATUS(rc) == 2);
}

TEST_CASE("locus-run fails with a reason on a prompt over the KV pool",
          "[cli]") {
    // i#1118: the engine refuses a prompt the pool can never hold, and
    // locus-run used to print nothing and exit 0.
    const std::string model =
        std::string(LOCUS_SOURCE_DIR) + "/tests/models/stories260K.gguf";
    if (!std::filesystem::exists(model)) {
        SKIP("model not present; run scripts/tests/fetch-test-model.sh");
    }
    std::string prompt;
    for (int i = 0; i < 20; ++i) {
        prompt += "Once upon a time ";
    }
    const auto log = std::filesystem::temp_directory_path() /
                     ("locus_run_pool_" + std::to_string(::getpid()));
    const std::string cmd = std::string("'") + LOCUS_RUN_BIN +
                            "' --backend scalar --ctx 32 '" + model + "' '" +
                            prompt + "' 4 >/dev/null 2>'" + log.string() +
                            "'";
    INFO(cmd);
    const int rc = std::system(cmd.c_str());
    std::ifstream in(log);
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    std::filesystem::remove(log);
    INFO(text);
    REQUIRE(WIFEXITED(rc));
    REQUIRE(WEXITSTATUS(rc) == 1);
    CHECK(text.find("KV blocks but the pool holds only") != std::string::npos);
    CHECK(text.find("--ctx") != std::string::npos);
}

TEST_CASE("the speculative flag parses", "[cli]") {
    std::array<const char*, 3> argv1 = {"prog", "--speculative",
                                        "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.speculative);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 2> argv2 = {"prog", "m.gguf"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE_FALSE(b.speculative);  // off by default
    REQUIRE(b.spec_draft == 0);    // the engine default
    REQUIRE_FALSE(b.spec_fixed);
}

TEST_CASE("the spec-draft and spec-fixed flags parse", "[cli]") {
    std::array<const char*, 5> argv1 = {"prog", "--spec-draft", "6",
                                        "--spec-fixed", "m.gguf"};
    auto a = locus_tools::parse_backend_args(
        static_cast<int>(argv1.size()),
        const_cast<char**>(argv1.data()));
    REQUIRE(a.spec_draft == 6);
    REQUIRE(a.spec_fixed);
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});

    std::array<const char*, 2> argv2 = {"prog", "--spec-draft=-1"};
    auto b = locus_tools::parse_backend_args(
        static_cast<int>(argv2.size()),
        const_cast<char**>(argv2.data()));
    REQUIRE(b.bad_number_flag == "--spec-draft");
}

// i#198: the positional numbers went through atoi, so "-1" tokens wrapped
// to 4294967295 and a mistyped port bound an OS-assigned one. Both
// checks run before the model loads, so no model is needed; a valid
// value with a missing model exits 1, which keeps these from passing
// emptily.
TEST_CASE("bad positional numbers exit 2", "[cli]") {
    const auto status = [](const std::string& bin,
                           const std::string& args) {
        const std::string cmd =
            "'" + bin + "' " + args + " >/dev/null 2>&1";
        INFO(cmd);
        const int rc = std::system(cmd.c_str());
        REQUIRE(WIFEXITED(rc));
        return WEXITSTATUS(rc);
    };
    for (const char* n : {"-1", "abc", "12abc", ""}) {
        REQUIRE(status(LOCUS_RUN_BIN, std::string("missing.gguf x '") +
                                          n + "'") == 2);
    }
    REQUIRE(status(LOCUS_RUN_BIN, "missing.gguf x 4") == 1);
    for (const char* p : {"-1", "0", "808O", "65536", "70000"}) {
        REQUIRE(status(LOCUS_SERVER_BIN,
                       std::string("missing.gguf '") + p + "'") == 2);
    }
    REQUIRE(status(LOCUS_SERVER_BIN, "missing.gguf 8080") == 1);
}

namespace {

/** parse_backend_args over `args` (argv[0] is added). */
locus_tools::BackendArgs parse_args(std::vector<std::string> args) {
    args.insert(args.begin(), "prog");
    std::vector<char*> argv;
    for (std::string& s : args) argv.push_back(s.data());
    return locus_tools::parse_backend_args(static_cast<int>(argv.size()),
                                           argv.data());
}

}  // namespace

// i#1694: an unknown flag, a value flag with no value and the "=" form
// of some flags went to the positional list, and the tools read only
// the first two or three, so "--auth-helper=/opt/auth" after the port
// served with no key check.
TEST_CASE("the shared flag parser refuses what it does not know",
          "[cli]") {
    SECTION("every value flag takes the = form like the space form") {
        for (const char* f :
             {"--auth-helper", "--prefix-cache-key-file", "--register",
              "--register-as", "--register-key-file", "--remote-experts",
              "--remote-experts-key-file", "--prefix-cache-helper",
              "--max-conns-per-ip", "--tcp-keepalive", "--host"}) {
            INFO(f);
            const std::string v =
                std::string(f) == "--max-conns-per-ip" ? "7"
                : std::string(f) == "--tcp-keepalive"  ? "5,6,7"
                                                       : "x=1";
            const auto sp = parse_args({f, v, "m.gguf"});
            const auto eq = parse_args({std::string(f) + "=" + v, "m.gguf"});
            CHECK(sp.error.empty());
            CHECK(eq.error.empty());
            CHECK(sp.bad_number_flag.empty());
            CHECK(eq.positional == std::vector<std::string>{"m.gguf"});
            CHECK(sp.positional == eq.positional);
            CHECK(sp.auth_helper == eq.auth_helper);
            CHECK(sp.prefix_cache_key_file == eq.prefix_cache_key_file);
            CHECK(sp.register_url == eq.register_url);
            CHECK(sp.register_as == eq.register_as);
            CHECK(sp.register_key_file == eq.register_key_file);
            CHECK(sp.remote_experts == eq.remote_experts);
            CHECK(sp.remote_experts_key_file == eq.remote_experts_key_file);
            CHECK(sp.prefix_cache_helper == eq.prefix_cache_helper);
            CHECK(sp.max_conns_per_ip == eq.max_conns_per_ip);
            CHECK(sp.tcp_keepalive_count == eq.tcp_keepalive_count);
            CHECK(sp.host == eq.host);
        }
        const auto a = parse_args({"m.gguf", "8080", "--auth-helper=/x"});
        CHECK(a.error.empty());
        CHECK(a.auth_helper == std::vector<std::string>{"/x"});
        CHECK(a.positional == std::vector<std::string>{"m.gguf", "8080"});
    }
    SECTION("an unknown flag is an error, in either form") {
        CHECK(parse_args({"--auth-helpr", "/x", "m.gguf"}).error ==
              "unknown flag --auth-helpr");
        CHECK(parse_args({"m.gguf", "--auth-helpr=/x"}).error ==
              "unknown flag --auth-helpr");
    }
    SECTION("a value flag with no value is an error") {
        CHECK(parse_args({"m.gguf", "8080", "--auth-helper"}).error ==
              "--auth-helper needs a value");
        // A missing value does not eat the next flag.
        const auto a = parse_args({"--auth-helper", "--timing", "m.gguf"});
        CHECK(a.error == "--auth-helper needs a value");
        CHECK(a.timing);
        CHECK(a.auth_helper.empty());
        // The = form can still pass such a value on purpose.
        CHECK(parse_args({"--chat-template=--x"}).chat_template == "--x");
    }
    SECTION("the helper -arg flags pass a value that starts with --") {
        const auto a = parse_args({"--auth-helper", "/h", "--auth-helper-arg",
                                   "--verbose", "m.gguf"});
        CHECK(a.error.empty());
        CHECK(a.auth_helper ==
              std::vector<std::string>{"/h", "--verbose"});
    }
    SECTION("a switch takes no value") {
        CHECK(parse_args({"--timing=1"}).error == "--timing takes no value");
    }
    SECTION("the first error is kept") {
        CHECK(parse_args({"--nope", "--timing=1"}).error ==
              "unknown flag --nope");
    }
    SECTION("-- ends the options; single-dash arguments are positional") {
        const auto a = parse_args({"m.gguf", "--", "--x", "-h", "4"});
        CHECK(a.error.empty());
        CHECK_FALSE(a.help);
        CHECK(a.positional ==
              std::vector<std::string>{"m.gguf", "--x", "-h", "4"});
        const auto b = parse_args({"m.gguf", "- item", "-1", "-"});
        CHECK(b.error.empty());
        CHECK(b.positional ==
              std::vector<std::string>{"m.gguf", "- item", "-1", "-"});
        CHECK(parse_args({"-h"}).help);
    }
    SECTION("positional_error names the first extra argument") {
        const auto a = parse_args({"m.gguf", "8080", "extra", "more"});
        CHECK(locus_tools::positional_error(a, 3) ==
              "unexpected argument 'more' (at most 3 arguments besides "
              "the flags)");
        CHECK(locus_tools::positional_error(a, 4).empty());
    }
}

TEST_CASE("locus-server and locus-run exit 2 on a refused argument",
          "[cli]") {
    const auto status = [](const std::string& bin,
                           const std::string& args) {
        const std::string cmd =
            "'" + bin + "' " + args + " >/dev/null 2>&1";
        INFO(cmd);
        const int rc = std::system(cmd.c_str());
        REQUIRE(WIFEXITED(rc));
        return WEXITSTATUS(rc);
    };
    // Each is refused before the model loads; the same line without the
    // bad part reaches the load and exits 1 (no model), so these do not
    // pass emptily.
    CHECK(status(LOCUS_SERVER_BIN, "missing.gguf 8080") == 1);
    CHECK(status(LOCUS_SERVER_BIN, "missing.gguf 8080 --auth-helpr /x") ==
          2);
    CHECK(status(LOCUS_SERVER_BIN, "missing.gguf 8080 --auth-helper") == 2);
    CHECK(status(LOCUS_SERVER_BIN, "missing.gguf 8080 extra") == 2);
    CHECK(status(LOCUS_SERVER_BIN, "--timing=1 missing.gguf") == 2);
    CHECK(status(LOCUS_RUN_BIN, "missing.gguf x 4") == 1);
    CHECK(status(LOCUS_RUN_BIN, "missing.gguf x 4 extra") == 2);
    CHECK(status(LOCUS_RUN_BIN, "--bogus missing.gguf x 4") == 2);
    // A prompt that starts with "-" is still a prompt.
    CHECK(status(LOCUS_RUN_BIN, "missing.gguf '- item' 4") == 1);
    CHECK(status(LOCUS_RUN_BIN, "missing.gguf -- '--x' 4") == 1);
    // --router as the first argument still runs the router, which has its
    // own parser (its --help exits 0; the shared parser would refuse
    // --router).
    CHECK(status(LOCUS_SERVER_BIN, "--router --help") == 0);
}

// i#625 F7: locus-server listens on loopback unless asked, and takes an
// auth helper as the router does.
TEST_CASE("the server host defaults to loopback and takes an auth helper",
          "[cli]") {
    const auto parse = [](std::vector<const char*> argv) {
        argv.insert(argv.begin(), "prog");
        return locus_tools::parse_backend_args(
            static_cast<int>(argv.size()), const_cast<char**>(argv.data()));
    };
    REQUIRE(parse({"m.gguf"}).host == "127.0.0.1");
    REQUIRE(parse({"--host", "*", "m.gguf"}).host.empty());  // every one
    REQUIRE(parse({"--host=*", "m.gguf"}).host.empty());
    REQUIRE(parse({"--host", "::1", "m.gguf"}).host == "::1");
    REQUIRE(parse({"m.gguf"}).auth_helper.empty());
    const auto a = parse({"--auth-helper", "/bin/h", "--auth-helper-arg",
                          "x", "--auth-helper-arg", "y", "m.gguf"});
    REQUIRE(a.auth_helper == std::vector<std::string>{"/bin/h", "x", "y"});
    REQUIRE(a.positional == std::vector<std::string>{"m.gguf"});
    // An argument without the helper is a usage error (exit 2).
    const std::string cmd = std::string("'") + LOCUS_SERVER_BIN +
                            "' --auth-helper-arg x missing.gguf "
                            ">/dev/null 2>&1";
    const int rc = std::system(cmd.c_str());
    REQUIRE(WIFEXITED(rc));
    REQUIRE(WEXITSTATUS(rc) == 2);
}

// i#1780: locus-server decides loopback as locus-stage, the driver and
// locus-router do (127.0.0.0/8, ::1, localhost). Off loopback with no
// auth helper it warns; on loopback with --register it says a router on
// another machine cannot reach it. "" is every interface ("*" maps to
// it in the parser).
TEST_CASE("locus-server's listen warnings use the shared loopback test",
          "[cli]") {
    using locus_tools::listen_warnings;
    const auto exposed = [](const std::vector<std::string>& w) {
        return std::any_of(w.begin(), w.end(), [](const std::string& s) {
            return s.find("no --auth-helper") != std::string::npos;
        });
    };
    const auto hint = [](const std::vector<std::string>& w) {
        return std::any_of(w.begin(), w.end(), [](const std::string& s) {
            return s.find("cannot reach this server") != std::string::npos;
        });
    };
    for (const char* lo : {"127.0.0.1", "127.0.0.2", "::1", "localhost"}) {
        INFO(lo);
        CHECK(listen_warnings(lo, false, false).empty());
        const auto w = listen_warnings(lo, false, true);
        CHECK_FALSE(exposed(w));
        CHECK(hint(w));
        CHECK(w.at(0).find(std::string("listening on ") + lo) !=
              std::string::npos);
    }
    for (const char* off : {"", "0.0.0.0", "10.0.0.5", "::", "fe80::1"}) {
        INFO("host '" << off << "'");
        CHECK(exposed(listen_warnings(off, false, false)));
        CHECK(listen_warnings(off, true, false).empty());
        CHECK_FALSE(hint(listen_warnings(off, false, true)));
        CHECK(listen_warnings(off, true, true).empty());
    }
}

TEST_CASE("remote-experts values parse as HOST:PORT=LO:HI", "[cli]") {
    // i#805: locus-run --remote-experts, expert parallelism (#781).
    locus_tools::RemoteExpertsSpec r;
    REQUIRE(locus_tools::parse_remote_experts("rpi.local:9201=32:64", r));
    CHECK(r.host == "rpi.local");
    CHECK(r.port == 9201);
    CHECK(r.lo == 32);
    CHECK(r.hi == 64);
    REQUIRE(locus_tools::parse_remote_experts("[::1]:9201=0:1", r));
    CHECK(r.host == "::1");
    for (const char* bad :
         {"rpi.local:9201", "rpi.local=32:64", ":9201=32:64",
          "rpi.local:0=32:64", "rpi.local:9201=64:32",
          "rpi.local:9201=32:32", "rpi.local:9201=-1:4",
          "rpi.local:9201=32", "rpi.local:9201=a:b"}) {
        INFO(bad);
        CHECK_FALSE(locus_tools::parse_remote_experts(bad, r));
    }
    // A bad value, or two ranges that overlap, is a usage error before
    // the model loads (exit 2).
    for (const char* flags :
         {"--remote-experts nope",
          "--remote-experts a:1=0:8 --remote-experts b:1=4:12",
          // i#850: a key for no expert host, or one that cannot be read.
          "--remote-experts-key-file missing.key",
          "--remote-experts a:1=0:8 "
          "--remote-experts-key-file missing.key"}) {
        INFO(flags);
        const std::string cmd = std::string("'") + LOCUS_RUN_BIN + "' " +
                                flags + " missing.gguf hi >/dev/null 2>&1";
        const int rc = std::system(cmd.c_str());
        REQUIRE(WIFEXITED(rc));
        REQUIRE(WEXITSTATUS(rc) == 2);
    }
}

TEST_CASE("locus-run's warmup is the prompt reversed (or one token "
          "with a disk prefix tier)",
          "[cli]") {
    const std::vector<int> ids = {5, 6, 7, 8};
    std::array<const char*, 2> plain = {"prog", "m.gguf"};
    const auto a = locus_tools::parse_backend_args(
        static_cast<int>(plain.size()), const_cast<char**>(plain.data()));
    // Same length, so the same prefill path; no shared prefix.
    REQUIRE(locus_tools::warmup_prompt(ids, a) ==
            std::vector<int>{8, 7, 6, 5});
    REQUIRE(locus_tools::warmup_prompt(std::vector<int>{}, a).empty());

    // A disk tier would get the warmup's full blocks at exit: one
    // token fills none.
    std::array<const char*, 4> disk = {"prog", "--prefix-cache-dir", "/x",
                                       "m.gguf"};
    const auto b = locus_tools::parse_backend_args(
        static_cast<int>(disk.size()), const_cast<char**>(disk.data()));
    REQUIRE(locus_tools::warmup_prompt(ids, b) == std::vector<int>{5});
    std::array<const char*, 4> helper = {"prog", "--prefix-cache-helper",
                                         "/bin/h", "m.gguf"};
    const auto c = locus_tools::parse_backend_args(
        static_cast<int>(helper.size()), const_cast<char**>(helper.data()));
    REQUIRE(locus_tools::warmup_prompt(ids, c) == std::vector<int>{5});
}
