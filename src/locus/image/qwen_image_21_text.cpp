#include "locus/image/qwen_image_21_text.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace locus::image::qwen_image_21_text {

Prompt prompt_ids(const tok::Tokenizer& tok, std::string_view text) {
    if (text.empty()) text = " ";  // Qwen has no bos: never an empty user
    const std::string sys = "<|im_start|>system\n" + std::string(kSystem) +
                            "<|im_end|>\n";
    const std::string head = sys + "<|im_start|>user\n";
    const std::string all = head + std::string(text) +
                            "<|im_end|>\n<|im_start|>assistant\n";
    const tok::TextRange user{head.size(), head.size() + text.size()};
    Prompt p;
    p.ids = tok.encode_literal(all, false, {&user, 1});
    p.drop = tok.encode_literal(sys, false, {}).size();
    if (p.ids.size() <= p.drop + 3) {
        throw std::runtime_error(
            "qwen image 21: the tokenizer lacks the chat tokens");
    }
    return p;
}

std::vector<float> embed(const model::TransformerModel& lm, const Prompt& p) {
    const auto n = static_cast<std::uint32_t>(p.ids.size());
    if (n <= p.drop) {
        throw std::invalid_argument(
            "qwen image 21: the prompt has no tokens past the system part");
    }
    const std::uint32_t E = lm.hparams().n_embd;
    const std::uint32_t bt = lm.make_cache(1).geometry().block_tokens;
    auto cache = lm.make_cache((n + bt - 1) / bt);
    auto ws = lm.make_workspace();
    kv::PagedKvCache::Seq seq;
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("qwen image 21: the KV cache is too small");
    }
    // The residual after the last layer: a tap there (its normed copy in
    // hidden is not used).
    const std::uint32_t taps[] = {lm.hparams().n_layers};
    std::vector<float> hidden(std::size_t{n} * E), tapped(hidden.size());
    ws.taps = taps;
    ws.tap_out = tapped;
    try {
        lm.forward_batch(p.ids, cache, seq, ws, hidden, false, {}, {}, true);
    } catch (...) {
        ws.taps = {};
        ws.tap_out = {};
        cache.release(seq);
        throw;
    }
    ws.taps = {};
    ws.tap_out = {};
    cache.release(seq);
    return {tapped.begin() + static_cast<std::ptrdiff_t>(p.drop * E),
            tapped.end()};
}

}  // namespace locus::image::qwen_image_21_text
