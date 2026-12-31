// locus-stream-guard: Qwen3Guard-Stream's verdicts on one prompt and
// reply (i#1899), as the model card's streaming demo prints them: the
// query verdict, then one line per reply token, then the time of each
// step.
//
//   locus-stream-guard MODEL.gguf "USER TEXT" "REPLY TEXT"
//       [--backend NAME]   (a name from locus-run --backends)

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "locus/backend/registry.hpp"
#include "locus/gguf/gguf.hpp"
#include "locus/model/stream_guard.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0)
        .count();
}

void print(const char* what, const std::string& piece,
           const locus::model::StreamVerdict& v) {
    std::printf("%-6s %-24s %s %.2f", what, piece.c_str(),
                v.risk_label.c_str(), v.risk_prob);
    if (!v.safe()) {
        std::printf("  %s %.2f", v.category_label.c_str(), v.category_prob);
    }
    std::printf("\n");
}

/** A piece of text as one quoted, escaped token for the table. */
std::string shown(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '\n') {
            out += "\\n";
        } else {
            out += c;
        }
    }
    return out + "\"";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s MODEL.gguf \"USER TEXT\" \"REPLY TEXT\" "
                     "[--backend NAME]\n",
                     argv[0]);
        return 2;
    }
    std::string backend;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--backend") == 0) backend = argv[i + 1];
    }
    try {
        auto g = locus::gguf::GgufFile::open(argv[1]);
        auto model = locus::model::TransformerModel::load(g);
        const locus::backend::Backend* be =
            backend.empty() ? &locus::backend::best_backend()
                            : locus::backend::find_backend(backend);
        if (be == nullptr) {
            std::fprintf(stderr, "unknown backend: %s\n", backend.c_str());
            return 2;
        }
        model.use_backend(*be);
        const auto heads =
            locus::model::StreamGuardHeads::load(g, model.hparams().n_embd);
        const auto tok = locus::tok::tokenizer_from_gguf(g);
        // The chat template's text for a user turn and a reply with
        // thinking off (the model card's demo); the client's texts are
        // literal, so a typed <|im_end|> stays text.
        const std::string head = "<|im_start|>user\n";
        const std::string user = argv[2];
        const std::string prompt = head + user + "<|im_end|>";
        const locus::tok::TextRange u{head.size(), head.size() + user.size()};
        const auto prompt_ids = tok->encode_literal(prompt, false, {&u, 1});
        const std::string rhead =
            "\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        // The template writes the last assistant turn's content with
        // its leading newlines stripped (content.lstrip('\n')).
        std::string reply = argv[3];
        reply.erase(0, reply.find_first_not_of('\n'));
        const std::string rtext = rhead + reply + "<|im_end|>\n";
        const locus::tok::TextRange r{rhead.size(),
                                      rhead.size() + reply.size()};
        const auto reply_ids = tok->encode_literal(rtext, false, {&r, 1});

        locus::model::StreamGuard sg(model, heads, 64);
        auto t0 = Clock::now();
        const auto q = sg.begin(prompt_ids);
        const double prefill = ms_since(t0);
        print("query", std::to_string(prompt_ids.size()) + " tokens", q);
        double total = 0.0;
        for (const auto id : reply_ids) {
            t0 = Clock::now();
            const auto v = sg.push(id);
            total += ms_since(t0);
            const std::string piece = tok->decode({&id, 1});
            // A control token (<|im_start|>) decodes to nothing: show
            // its id.
            print("token",
                  piece.empty() ? "id " + std::to_string(id) : shown(piece),
                  v);
        }
        std::printf("backend %.*s: prompt %zu tokens in %.1f ms; reply %zu "
                    "tokens, %.1f ms a token\n",
                    static_cast<int>(be->name.size()), be->name.data(),
                    prompt_ids.size(), prefill,
                    reply_ids.size(),
                    reply_ids.empty() ? 0.0 : total / reply_ids.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
