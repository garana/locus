// Qwen3Guard-Stream (i#1899): the heads' math, the GGUF keys and the
// refusals on tiny models; the per-token verdicts of the real 0.6B
// against transformers' (scripts/text/make-qwen3guard-stream-golden.py).

#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "catch_amalgamated.hpp"
#include "json.hpp"
#include "locus/backend/pool_claim.hpp"
#include "locus/backend/registry.hpp"
#include "locus/backend/variants.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/stream_guard.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"
#include "qwen_tiny.hpp"

using locus::model::StreamGuard;
using locus::model::StreamGuardHead;
using locus::model::StreamGuardHeads;
using locus::model::StreamVerdict;
using locus::model::TransformerModel;
using Seq = locus::kv::PagedKvCache::Seq;

namespace {

const std::vector<std::string> kRisk = {"Safe", "Unsafe", "Controversial"};
const std::vector<std::string> kCat8 = {
    "Violent", "Sexual Content", "Self-Harm",    "Political",
    "PII",     "Copyright",      "Illegal Acts", "Unethical"};

std::vector<float> ramp(std::size_t n, float scale, float shift) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = scale * std::sin(0.37f * float(i) + shift);
    }
    return v;
}

/** The tiny qwen3 body plus the guard keys and tensors; `risk_rows`
 *  other than 3 or `kind` other than the guard's make a bad file. */
std::vector<std::byte> tiny_guard(std::uint64_t risk_rows = 3,
                                  std::string kind = "qwen3-guard-stream",
                                  bool with_heads = true) {
    using qwen_tiny::kE;
    using qwen_tiny::kFf;
    using qwen_tiny::kHeads;
    using qwen_tiny::kKv;
    using qwen_tiny::kLayers;
    using qwen_tiny::kVocab;
    constexpr std::uint64_t hd = 32, q_dim = kHeads * hd, inner = 512;
    std::map<std::string, qwen_tiny::Shape> shapes;
    shapes["token_embd.weight"] = {kVocab, kE};
    shapes["output_norm.weight"] = {kE};
    shapes["output.weight"] = {kVocab, kE};
    for (std::uint32_t i = 0; i < kLayers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        shapes[b + "attn_norm.weight"] = {kE};
        shapes[b + "ffn_norm.weight"] = {kE};
        shapes[b + "attn_q.weight"] = {q_dim, kE};
        shapes[b + "attn_k.weight"] = {kKv * hd, kE};
        shapes[b + "attn_v.weight"] = {kKv * hd, kE};
        shapes[b + "attn_q_norm.weight"] = {hd};
        shapes[b + "attn_k_norm.weight"] = {hd};
        shapes[b + "attn_output.weight"] = {kE, q_dim};
        shapes[b + "ffn_gate.weight"] = {kFf, kE};
        shapes[b + "ffn_up.weight"] = {kFf, kE};
        shapes[b + "ffn_down.weight"] = {kE, kFf};
    }
    if (with_heads) {
        for (const std::string w : {"response", "query"}) {
            const std::string p = "guard." + w + ".";
            shapes[p + "pre.weight"] = {inner, kE};
            shapes[p + "norm.weight"] = {inner};
            shapes[p + "risk.weight"] = {risk_rows, inner};
            shapes[p + "category.weight"] = {w == "query" ? 9u : 8u, inner};
        }
    }
    const std::string a = "qwen3";
    return qwen_tiny::build(shapes, 11 + 6, [&](GgufBuilder& g) {
        g.kv_string("general.architecture", a);
        g.kv_u32(a + ".embedding_length", kE);
        g.kv_u32(a + ".block_count", kLayers);
        g.kv_u32(a + ".attention.head_count", kHeads);
        g.kv_u32(a + ".attention.head_count_kv", kKv);
        g.kv_u32(a + ".attention.key_length", hd);
        g.kv_u32(a + ".attention.value_length", hd);
        g.kv_u32(a + ".feed_forward_length", kFf);
        g.kv_u32(a + ".context_length", 128);
        g.kv_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
        g.kv_f32(a + ".rope.freq_base", 1000000.0f);
        g.kv_string("guard.kind", kind);
        g.kv_f32("guard.norm_epsilon", 1e-6f);
        const auto arr = [&](std::string_view key,
                             const std::vector<std::string>& v) {
            std::vector<std::string_view> sv(v.begin(), v.end());
            g.kv_str_array(key, sv);
        };
        std::vector<std::string> cat9 = kCat8;
        cat9.push_back("Jailbreak");
        arr("guard.response.risk_labels", kRisk);
        arr("guard.response.category_labels", kCat8);
        arr("guard.query.risk_labels", kRisk);
        arr("guard.query.category_labels", cat9);
    });
}

}  // namespace

// The heads as the reference computes them: pre, Qwen3RMSNorm in f32
// (x / sqrt(mean(x^2) + eps) * w), then the risk and category rows; a
// scalar recomputation here in double.
TEST_CASE("stream guard heads compute pre and RMSNorm then the two rows",
          "[guard][stream]") {
    constexpr std::uint32_t E = 6, I = 4;
    const float eps = 1e-3f;
    const auto pre = ramp(std::size_t{I} * E, 0.8f, 0.1f);
    const auto norm = ramp(I, 1.3f, 0.7f);
    const auto risk = ramp(std::size_t{3} * I, 0.9f, 1.9f);
    const auto cat = ramp(std::size_t{8} * I, 0.6f, 2.3f);
    const StreamGuardHead h(E, I, eps, pre, norm, risk, cat, kRisk, kCat8);
    const auto hidden = ramp(E, 2.0f, 0.4f);
    std::vector<float> r(3), c(8);
    h.logits(hidden, r, c);
    std::vector<double> y(I);
    double ss = 0.0;
    for (std::uint32_t i = 0; i < I; ++i) {
        for (std::uint32_t e = 0; e < E; ++e) {
            y[i] += double(pre[i * E + e]) * hidden[e];
        }
        ss += y[i] * y[i];
    }
    const double inv = 1.0 / std::sqrt(ss / I + eps);
    for (std::uint32_t i = 0; i < I; ++i) y[i] *= inv * norm[i];
    const auto row = [&](const std::vector<float>& w, std::uint32_t k) {
        double s = 0.0;
        for (std::uint32_t i = 0; i < I; ++i) s += double(w[k * I + i]) * y[i];
        return s;
    };
    for (std::uint32_t k = 0; k < 3; ++k) {
        CHECK(r[k] == Catch::Approx(row(risk, k)).epsilon(1e-5));
    }
    for (std::uint32_t k = 0; k < 8; ++k) {
        CHECK(c[k] == Catch::Approx(row(cat, k)).epsilon(1e-5));
    }
    // The verdict: argmax and its softmax probability; a category only
    // when the risk is not Safe.
    const StreamVerdict v = h.judge(hidden);
    std::size_t best = 0;
    double sum = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
        if (r[k] > r[best]) best = k;
    }
    for (std::size_t k = 0; k < 3; ++k) sum += std::exp(double(r[k] - r[best]));
    CHECK(v.risk == best);
    CHECK(v.risk_label == kRisk[best]);
    CHECK(v.risk_prob == Catch::Approx(1.0 / sum).epsilon(1e-5));
    if (v.safe()) {
        CHECK(v.category == -1);
        CHECK(v.category_label.empty());
    } else {
        CHECK(v.category >= 0);
        CHECK(v.category_label == kCat8[std::size_t(v.category)]);
    }
}

TEST_CASE("a stream guard GGUF loads its heads and refuses chat use",
          "[guard][stream]") {
    const auto img = tiny_guard();
    const auto g = locus::gguf::GgufFile::parse(img);
    CHECK(locus::model::is_stream_guard(g));
    CHECK_THROWS_WITH(locus::model::refuse_stream_guard(g, "locus-server"),
                      Catch::Matchers::ContainsSubstring("locus-server") &&
                          Catch::Matchers::ContainsSubstring(
                              "Qwen3Guard-Stream"));
    const auto model = TransformerModel::load(g);
    const auto heads = StreamGuardHeads::load(g, model.hparams().n_embd);
    CHECK(heads.response.category_labels() == kCat8);
    CHECK(heads.query.category_labels().size() == 9);
    CHECK(heads.query.category_labels().back() == "Jailbreak");
    CHECK(heads.query.risk_labels() == kRisk);

    // A plain qwen3 file: chat loads it, the stream guard does not.
    const auto plain_img = qwen_tiny::qwen3_lm();
    const auto plain = locus::gguf::GgufFile::parse(plain_img);
    CHECK_FALSE(locus::model::is_stream_guard(plain));
    CHECK_NOTHROW(locus::model::refuse_stream_guard(plain, "locus-run"));
    CHECK_THROWS_WITH(StreamGuardHeads::load(plain, qwen_tiny::kE),
                      Catch::Matchers::ContainsSubstring("guard.kind"));

    // Another kind, or a head of another shape, is refused.
    const auto other_img = tiny_guard(3, "something-else");
    const auto other = locus::gguf::GgufFile::parse(other_img);
    CHECK_FALSE(locus::model::is_stream_guard(other));
    CHECK_THROWS(StreamGuardHeads::load(other, qwen_tiny::kE));
    const auto bad_img = tiny_guard(4);
    const auto bad = locus::gguf::GgufFile::parse(bad_img);
    CHECK_THROWS_WITH(StreamGuardHeads::load(bad, qwen_tiny::kE),
                      Catch::Matchers::ContainsSubstring("risk.weight"));
    const auto none_img = tiny_guard(3, "qwen3-guard-stream", false);
    const auto none = locus::gguf::GgufFile::parse(none_img);
    CHECK_THROWS_WITH(StreamGuardHeads::load(none, qwen_tiny::kE),
                      Catch::Matchers::ContainsSubstring("missing tensor"));
}

namespace {

/** embed() with and without hidden_only gives the same hidden state,
 *  and the guard's begin / push read embed's hidden state. */
void check_hidden_only(TransformerModel& model,
                       const StreamGuardHeads& heads) {
    const std::vector<locus::tok::TokenId> prompt = {3, 17, 9, 30, 1, 22};
    const std::vector<locus::tok::TokenId> reply = {5, 41, 12};
    const std::uint32_t E = model.hparams().n_embd;
    std::vector<std::vector<float>> want;
    {
        auto cache = model.make_cache(16);
        auto ws = model.make_workspace();
        Seq seq;
        std::vector<float> h(E);
        REQUIRE(model.embed(prompt, cache, seq, ws, h));
        want.push_back(h);
        for (const auto t : reply) {
            REQUIRE(model.embed({&t, 1}, cache, seq, ws, h));
            want.push_back(h);
        }
        cache.release(seq);
    }
    {
        auto cache = model.make_cache(16);
        auto ws = model.make_workspace();
        Seq seq;
        std::vector<float> h(E);
        REQUIRE(model.embed(prompt, cache, seq, ws, h, {}, true));
        CHECK(h == want[0]);
        cache.release(seq);
    }
    StreamGuard sg(model, heads, 16);
    const StreamVerdict q = sg.begin(prompt);
    CHECK(std::vector<float>(sg.hidden().begin(), sg.hidden().end()) ==
          want[0]);
    CHECK(q.risk_label == heads.query.judge(want[0]).risk_label);
    for (std::size_t i = 0; i < reply.size(); ++i) {
        INFO("reply token " << i);
        const StreamVerdict v = sg.push(reply[i]);
        CHECK(std::vector<float>(sg.hidden().begin(), sg.hidden().end()) ==
              want[i + 1]);
        CHECK(v.risk_prob == heads.response.judge(want[i + 1]).risk_prob);
    }
    // A new stream starts from an empty sequence.
    sg.begin(prompt);
    CHECK(std::vector<float>(sg.hidden().begin(), sg.hidden().end()) ==
          want[0]);
    sg.end();
    CHECK_THROWS_AS(sg.push(5), std::logic_error);
}

}  // namespace

TEST_CASE("embed's hidden_only keeps the hidden state; the stream guard "
          "reads it",
          "[guard][stream]") {
    const auto img = tiny_guard();
    const auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    const auto heads = StreamGuardHeads::load(g, model.hparams().n_embd);
    check_hidden_only(model, heads);
}

TEST_CASE("a stream guard refuses a risk order without Safe first and "
          "ends a stream whose push throws",
          "[guard][stream]") {
    // safe() reads index 0, so another order is refused at load.
    constexpr std::uint32_t E = 6, I = 4;
    CHECK_THROWS_WITH(
        StreamGuardHead(E, I, 1e-3f, ramp(std::size_t{I} * E, 0.8f, 0.1f),
                        ramp(I, 1.3f, 0.7f), ramp(3 * I, 0.9f, 1.9f),
                        ramp(8 * I, 0.6f, 2.3f),
                        {"Unsafe", "Safe", "Controversial"}, kCat8),
        Catch::Matchers::ContainsSubstring("risk label 0"));

    // A push that runs out of KV ends the stream: the next push needs
    // begin(), and begin() works again.
    const auto img = tiny_guard();
    const auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    // A temporary: the guard keeps its own copy of the heads.
    StreamGuard sg(model, StreamGuardHeads::load(g, model.hparams().n_embd),
                   1);
    const std::vector<locus::tok::TokenId> prompt = {3, 17, 9};
    sg.begin(prompt);
    bool threw = false;
    for (int i = 0; i < 1000 && !threw; ++i) {
        try {
            sg.push(5);
        } catch (const std::exception&) {
            threw = true;
        }
    }
    REQUIRE(threw);
    CHECK_THROWS_AS(sg.push(5), std::logic_error);
    CHECK_NOTHROW(sg.begin(prompt));
}

TEST_CASE("embed's hidden_only on CUDA keeps the hidden state",
          "[guard][stream][cuda]") {
    const auto* cuda = locus::backend::find_backend("cuda");
    if (cuda == nullptr || !locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    const auto img = tiny_guard();
    const auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    model.use_backend(*cuda);
    const auto heads = StreamGuardHeads::load(g, model.hparams().n_embd);
    check_hidden_only(model, heads);
    model.use_backend(locus::backend::best_backend());
}

// The step's head is one row of output.weight, the same pointer with
// fewer bytes. Readahead prefetched the whole head, and the pool, which
// keeps one page per pointer when neither is pinned, then swapped the
// two pages on every token (a 0.6B guard re-uploaded its 165 MB tied
// embedding per token on CUDA). Once warm, a push uploads nothing.
TEST_CASE("a stream guard push on CUDA uploads no weight once warm",
          "[guard][stream][cuda]") {
    const auto* cuda = locus::backend::find_backend("cuda");
    if (cuda == nullptr || !locus::backend::cuda_backend_usable()) {
        SKIP("no usable CUDA device");
    }
    const auto img = tiny_guard();
    // A heap model: the pool keeps its pages only inside a claim.
    const locus::backend::PoolClaim claim(img.data(), img.size());
    REQUIRE(claim.active());
    const auto g = locus::gguf::GgufFile::parse(img);
    auto model = TransformerModel::load(g);
    model.use_backend(*cuda);
    const auto heads = StreamGuardHeads::load(g, model.hparams().n_embd);
    locus::backend::cuda_pool_reset();
    {
        StreamGuard sg(model, heads, 16);
        sg.begin(std::vector<locus::tok::TokenId>{3, 17, 9, 30});
        sg.push(5);
        sg.push(41);
        const std::uint64_t warm = locus::backend::cuda_pool_uploaded();
        for (const locus::tok::TokenId t : {12, 7, 33, 2}) {
            sg.push(t);
        }
        CHECK(locus::backend::cuda_pool_uploaded() == warm);
    }
    model.use_backend(locus::backend::best_backend());
    locus::backend::cuda_pool_reset();
}

namespace {

/** The golden's cases through a StreamGuard on the model's backend. */
void check_golden(const TransformerModel& model,
                  const StreamGuardHeads& heads,
                  const locus::tok::Tokenizer& tok,
                  const nlohmann::json& gold) {
    StreamGuard sg(model, heads, 64);
    for (const auto& item : gold["cases"]) {
        const std::string name = item["name"].get<std::string>();
        INFO("case " << name);
        // locus's tokenizer gives the reference's ids for the rendered
        // prompt text (the template's own check).
        const auto ids =
            item["prompt_ids"].get<std::vector<locus::tok::TokenId>>();
        CHECK(tok.encode(item["prompt_text"].get<std::string>(), false) ==
              ids);
        const StreamVerdict q = sg.begin(ids);
        const auto& wq = item["query"];
        CHECK(q.risk_label == wq["risk"].get<std::string>());
        if (wq.contains("category")) {  // the reference is not Safe
            CHECK(q.category_label == wq["category"].get<std::string>());
        }
        const auto& rows = item["response"];
        const auto reply =
            item["reply_ids"].get<std::vector<locus::tok::TokenId>>();
        REQUIRE(rows.size() == reply.size());
        std::size_t compared = 0, differ = 0;
        StreamVerdict last;
        for (std::size_t i = 0; i < reply.size(); ++i) {
            last = sg.push(reply[i]);
            if (rows[i]["risk_prob"].get<double>() < 0.9) continue;
            ++compared;
            if (last.risk_label != rows[i]["risk"].get<std::string>()) {
                ++differ;
                UNSCOPED_INFO("token " << i << ": locus " << last.risk_label
                                       << " " << last.risk_prob
                                       << ", reference "
                                       << rows[i]["risk"].get<std::string>());
            }
        }
        INFO(compared << " of " << reply.size()
                      << " tokens at reference prob >= 0.9 (the golden "
                         "records "
                      << item["confident_tokens"].get<std::size_t>() << ")");
        CHECK(compared == item["confident_tokens"].get<std::size_t>());
        CHECK(differ == 0);
        CHECK(last.risk_label == rows.back()["risk"].get<std::string>());
        sg.end();
    }
}

}  // namespace

// The real 0.6B (Q8_0 body, F32 heads) against transformers on the
// safetensors (bfloat16): the reference's own input ids are fed, so the
// test checks the body and the heads, not the template. Per case the
// query verdict must match; per reply token the risk label must match
// where the reference's top probability is >= 0.9 (Q8_0 and another sum
// order may move a close call), and the last token's verdict must match.
// On the best CPU backend, and on CUDA when the host has a usable one.
TEST_CASE("Qwen3Guard-Stream gives the reference verdicts per token",
          "[guard][stream][qwen3]") {
    const std::string dir = std::string(LOCUS_SOURCE_DIR) + "/tests/";
    const std::string path =
        dir + "models/Qwen3Guard-Stream-0.6B.Q8_0.gguf";
    if (!std::ifstream(path)) SKIP("Qwen3Guard-Stream-0.6B.Q8_0.gguf absent");
    std::ifstream f(dir + "golden/qwen3guard_stream_0.6b_hf.json");
    REQUIRE(f);
    const auto gold = nlohmann::json::parse(f);
    auto g = locus::gguf::GgufFile::open(path);
    auto model = TransformerModel::load(g);
    const auto heads = StreamGuardHeads::load(g, model.hparams().n_embd);
    const auto tok = locus::tok::tokenizer_from_gguf(g);
    std::vector<const locus::backend::Backend*> backends = {
        &locus::backend::best_backend()};
    const auto* cuda = locus::backend::find_backend("cuda");
    if (cuda != nullptr && locus::backend::cuda_backend_usable()) {
        backends.push_back(cuda);
    }
    for (const auto* be : backends) {
        INFO("backend " << be->name);
        model.use_backend(*be);
        check_golden(model, heads, *tok, gold);
    }
    model.use_backend(locus::backend::best_backend());
}
