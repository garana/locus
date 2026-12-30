// i#1901: gpt-oss's harmony chat format: the prompt as the official
// gpt-oss-safeguard chat_template.jinja renders a text chat, and the
// split of a reply into reasoning and answer by token ids.

#include <map>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "gguf_builder.hpp"
#include "locus/chat/harmony.hpp"
#include "locus/chat/template.hpp"
#include "locus/gguf/gguf.hpp"

using locus::chat::ChatTemplate;
using locus::chat::HarmonyReply;
using locus::chat::Message;
using locus::tok::TokenId;
using Family = locus::chat::ChatTemplate::Family;

namespace {

/** A vocab of whole words: the harmony markers (control tokens, which
 *  decode to nothing) and a few text words. */
class FakeTok final : public locus::tok::Tokenizer {
  public:
    explicit FakeTok(bool markers) {
        const char* words[] = {"<|start|>", "<|channel|>", "<|message|>",
                               "<|end|>",   "<|return|>",  "<|call|>",
                               "assistant", "analysis",    "final",
                               "commentary", " to=functions.f", "Hi",
                               " there",    "think",       " hard"};
        for (const char* w : words) {
            if (!markers && std::string(w) == "<|call|>") continue;
            ids_[w] = static_cast<TokenId>(pieces_.size());
            pieces_.push_back(w);
        }
    }
    TokenId id(const std::string& w) const { return ids_.at(w); }

    std::vector<TokenId> encode(std::string_view text,
                                bool) const override {
        const auto it = ids_.find(std::string(text));
        if (it != ids_.end()) return {it->second};
        return {0, 0};  // not one token
    }
    std::string decode(std::span<const TokenId> ids) const override {
        std::string out;
        for (TokenId t : ids) {
            const std::string& p = pieces_[t];
            if (p.size() > 2 && p.front() == '<' && p[1] == '|') continue;
            out += p;
        }
        return out;
    }
    std::string_view piece(TokenId id) const override { return pieces_[id]; }
    std::size_t vocab_size() const override { return pieces_.size(); }
    TokenId bos_id() const override { return 0; }
    TokenId eos_id() const override { return id("<|return|>"); }

  private:
    std::vector<std::string> pieces_;
    std::map<std::string, TokenId> ids_;
};

std::vector<TokenId> ids_of(const FakeTok& t,
                            const std::vector<std::string>& words) {
    std::vector<TokenId> out;
    for (const auto& w : words) out.push_back(t.id(w));
    return out;
}

}  // namespace

TEST_CASE("harmony template detection and name", "[chat][harmony]") {
    // The start of the official template's main logic.
    GgufBuilder b;
    b.header(0, 1).kv_string("tokenizer.chat_template",
                             R"({{- "<|start|>system<|message|>" }}
{{- build_system_message() }}
{{- "<|end|>" }}
{{- "<|start|>assistant<|channel|>final<|message|>" + message.content }})");
    auto g = locus::gguf::GgufFile::parse(b.bytes());
    CHECK(ChatTemplate::from_gguf(g).family() == Family::kHarmony);
    CHECK(ChatTemplate(Family::kHarmony).name() == "harmony");
    CHECK(ChatTemplate::from_name("harmony")->family() == Family::kHarmony);
}

TEST_CASE("harmony renders a text chat as the gpt-oss template",
          "[chat][harmony]") {
    const ChatTemplate t(Family::kHarmony);
    locus::chat::RenderOptions opt;
    opt.date = "2026-12-30";
    const std::string sys =
        "<|start|>system<|message|>You are ChatGPT, a large language model "
        "trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: "
        "2026-12-30\n\nReasoning: medium\n\n# Valid channels: analysis, "
        "commentary, final. Channel must be included for every "
        "message.<|end|>";

    SECTION("a user turn") {
        const std::vector<Message> m = {{"user", "hi"}};
        CHECK(t.render(m, true, opt).text ==
              sys + "<|start|>user<|message|>hi<|end|><|start|>assistant");
    }
    SECTION("a system turn is the developer block; effort low") {
        opt.reasoning_effort = "low";
        const std::vector<Message> m = {{"system", "Be brief."},
                                        {"user", "hi"},
                                        {"assistant", "Hello."},
                                        {"system", "dropped"},
                                        {"user", "bye"}};
        std::string want = sys;
        want.replace(want.find("Reasoning: medium"), 17, "Reasoning: low");
        want +=
            "<|start|>developer<|message|># Instructions\n\nBe brief.<|end|>"
            "<|start|>user<|message|>hi<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Hello.<|end|>"
            "<|start|>user<|message|>bye<|end|><|start|>assistant";
        const auto p = t.render(m, true, opt);
        CHECK(p.text == want);
        // The four rendered messages' ranges; the second system turn
        // is not in the prompt.
        REQUIRE(p.content.size() == 4);
        CHECK(p.text.substr(p.content[0].begin,
                            p.content[0].end - p.content[0].begin) ==
              "Be brief.");
    }
    SECTION("an empty system turn renders no developer block") {
        const std::vector<Message> m = {{"system", ""}, {"user", "hi"}};
        CHECK(t.render(m, true, opt).text ==
              sys + "<|start|>user<|message|>hi<|end|><|start|>assistant");
    }
    SECTION("a finished last assistant turn ends with <|return|>") {
        const std::vector<Message> m = {{"user", "hi"},
                                        {"assistant", "Hello."}};
        CHECK(t.render(m, false, opt).text ==
              sys + "<|start|>user<|message|>hi<|end|>"
                    "<|start|>assistant<|channel|>final<|message|>Hello."
                    "<|return|>");
    }
    SECTION("no date given: today's, as YYYY-MM-DD") {
        const std::vector<Message> m = {{"user", "hi"}};
        const std::string text = t.render(m).text;
        const auto at = text.find("Current date: ");
        REQUIRE(at != std::string::npos);
        const std::string d = text.substr(at + 14, 10);
        CHECK(d.size() == 10);
        CHECK(d[4] == '-');
        CHECK(d[7] == '-');
        CHECK(text.substr(at + 24, 2) == "\n\n");
    }
}

// The reference: transformers 5.24.1 apply_chat_template on
// gpt-oss-safeguard-20b's chat_template.jinja (commit 8a11e17b),
// strftime_now pinned to 2026-12-30.
TEST_CASE("harmony renders the reference fixtures", "[chat][harmony]") {
    struct Fixture {
        std::vector<Message> messages;
        std::string effort;
        bool add_generation_prompt;
        std::string text;
    };
    const std::string head =
        "<|start|>system<|message|>You are ChatGPT, a large language model "
        "trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: "
        "2026-12-30\n\nReasoning: ";
    const std::string channels =
        "\n\n# Valid channels: analysis, commentary, final. Channel must be "
        "included for every message.<|end|>";
    const Fixture fixtures[] = {
        {{{"user", "hi"}},
         "medium",
         true,
         head + "medium" + channels +
             "<|start|>user<|message|>hi<|end|><|start|>assistant"},
        {{{"system", "Be brief."},
          {"user", "hi"},
          {"assistant", "Hello."},
          {"system", "dropped"},
          {"user", "bye"}},
         "low",
         true,
         head + "low" + channels +
             "<|start|>developer<|message|># Instructions\n\nBe "
             "brief.<|end|><|start|>user<|message|>hi<|end|><|start|>"
             "assistant<|channel|>final<|message|>Hello.<|end|><|start|>"
             "user<|message|>bye<|end|><|start|>assistant"},
        {{{"developer", "Answer in French."}, {"user", "What is 2+2?"}},
         "high",
         true,
         head + "high" + channels +
             "<|start|>developer<|message|># Instructions\n\nAnswer in "
             "French.<|end|><|start|>user<|message|>What is "
             "2+2?<|end|><|start|>assistant"},
        {{{"system", ""}, {"user", "hi"}},
         "medium",
         true,
         head + "medium" + channels +
             "<|start|>user<|message|>hi<|end|><|start|>assistant"},
        {{{"user", "hi"}, {"assistant", "Hello."}},
         "medium",
         false,
         head + "medium" + channels +
             "<|start|>user<|message|>hi<|end|><|start|>assistant<|channel|>"
             "final<|message|>Hello.<|return|>"},
    };
    const ChatTemplate t(Family::kHarmony);
    for (std::size_t i = 0; i < std::size(fixtures); ++i) {
        const Fixture& f = fixtures[i];
        INFO("fixture " << i + 1);
        locus::chat::RenderOptions opt;
        opt.date = "2026-12-30";
        opt.reasoning_effort = f.effort;
        CHECK(t.render(f.messages, f.add_generation_prompt, opt).text ==
              f.text);
    }
}

TEST_CASE("harmony reply splits reasoning from the answer",
          "[chat][harmony]") {
    const FakeTok t(true);
    auto r = HarmonyReply::from(t);
    REQUIRE(r.has_value());
    // The prompt ends with "<|start|>assistant": the reply opens in a
    // header.
    const auto reply =
        ids_of(t, {"<|channel|>", "analysis", "<|message|>", "think",
                   " hard", "<|end|>", "<|start|>", "assistant",
                   "<|channel|>", "final", "<|message|>", "Hi", " there",
                   "<|return|>", "Hi"});
    std::vector<TokenId> reasoning, content;
    r->split(reply, reasoning, content);
    CHECK(t.decode(reasoning) == "think hard");
    CHECK(t.decode(content) == "Hi there");
    CHECK(r->done());
    CHECK(r->saw_final());

    // One token at a time, as a stream.
    auto s = HarmonyReply::from(t);
    using Part = HarmonyReply::Part;
    std::vector<Part> parts;
    for (TokenId id : reply) parts.push_back(s->push(id));
    CHECK(parts[3] == Part::kReasoning);
    CHECK(parts[5] == Part::kNone);
    CHECK(parts[11] == Part::kContent);
    CHECK(parts[14] == Part::kNone);  // after <|return|>
}

TEST_CASE("harmony reply: commentary is reasoning and a call ends it",
          "[chat][harmony]") {
    const FakeTok t(true);
    auto r = HarmonyReply::from(t);
    REQUIRE(r.has_value());
    // A tool call header: channel name with a recipient suffix.
    const auto reply = ids_of(
        t, {"<|channel|>", "commentary", " to=functions.f", "<|message|>",
            "think", "<|call|>", "Hi"});
    std::vector<TokenId> reasoning, content;
    r->split(reply, reasoning, content);
    CHECK(t.decode(reasoning) == "think");
    CHECK(content.empty());
    CHECK(r->done());
    CHECK_FALSE(r->saw_final());
}

TEST_CASE("harmony reply needs every marker as one token",
          "[chat][harmony]") {
    const FakeTok t(false);  // no <|call|>
    CHECK_FALSE(HarmonyReply::from(t).has_value());
}
