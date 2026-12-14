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

EditPrompt prompt_ids_edit(const tok::Tokenizer& tok, std::string_view text,
                           std::span<const Grid> grids) {
    if (text.empty()) text = " ";
    const auto one = [&](const char* s) {
        const auto v = tok.encode_literal(s, false, {});
        if (v.size() != 1) {
            throw std::runtime_error(std::string("qwen image 21: the "
                                                 "tokenizer has no ") +
                                     s);
        }
        return v[0];
    };
    const tok::TokenId pad = one("<|image_pad|>");
    const std::string sys = "<|im_start|>system\n" + std::string(kSystem) +
                            "<|im_end|>\n";
    std::string all = sys + "<|im_start|>user\n";
    for (std::size_t k = 0; k < grids.size(); ++k) {
        if (grids[k].h == 0 || grids[k].w == 0) {
            throw std::invalid_argument("qwen image 21: an empty grid");
        }
        all += (k > 0 ? " <image" : "<image") + std::to_string(k + 1) +
               "><|vision_start|>";
        for (std::uint32_t i = 0; i < grids[k].h * grids[k].w; ++i) {
            all += "<|image_pad|>";
        }
        all += "<|vision_end|>";
    }
    const tok::TextRange user{all.size(), all.size() + text.size()};
    all += std::string(text) + "<|im_end|>\n<|im_start|>assistant\n";
    EditPrompt p;
    p.ids = tok.encode_literal(all, false, {&user, 1});
    p.drop = tok.encode_literal(sys, false, {}).size();
    p.pos.resize(p.ids.size());
    std::uint32_t next = 0;
    std::size_t img = 0;
    for (std::size_t i = 0; i < p.ids.size();) {
        if (p.ids[i] != pad) {
            p.pos[i++] = {next, next, next};
            ++next;
            continue;
        }
        if (img == grids.size()) {
            throw std::runtime_error("qwen image 21: more pads than images");
        }
        const Grid g = grids[img++];
        for (std::uint32_t r = 0; r < g.h; ++r) {
            for (std::uint32_t c = 0; c < g.w; ++c, ++i) {
                if (i == p.ids.size() || p.ids[i] != pad) {
                    throw std::runtime_error("qwen image 21: an image's "
                                             "pads were split");
                }
                p.pos[i] = {next, next + r, next + c};
                p.image_rows.push_back(static_cast<std::uint32_t>(i));
            }
        }
        next += std::max(g.h, g.w);
    }
    if (img != grids.size()) {
        throw std::runtime_error("qwen image 21: fewer pads than images");
    }
    return p;
}

std::vector<float> embed_edit(const model::TransformerModel& lm,
                              const EditPrompt& p,
                              std::span<const float> embeds,
                              std::span<const float> deepstack) {
    const auto n = static_cast<std::uint32_t>(p.ids.size());
    const std::uint32_t E = lm.hparams().n_embd;
    const std::size_t per = p.image_rows.size() * E;
    if (n <= p.drop || p.pos.size() != n || embeds.size() != per ||
        (per == 0 ? !deepstack.empty() : deepstack.size() % per != 0)) {
        throw std::invalid_argument(
            "qwen image 21: embed_edit needs an edit prompt, its images' "
            "embeddings and whole deepstack blocks");
    }
    const std::uint32_t bt = lm.make_cache(1).geometry().block_tokens;
    auto cache = lm.make_cache((n + bt - 1) / bt);
    auto ws = lm.make_workspace();
    kv::PagedKvCache::Seq seq;
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("qwen image 21: the KV cache is too small");
    }
    std::vector<const float*> rows(n, nullptr);
    for (std::size_t i = 0; i < p.image_rows.size(); ++i) {
        rows[p.image_rows[i]] = embeds.data() + i * E;
    }
    const std::size_t k =
        per == 0 ? 0
                 : std::min<std::size_t>(deepstack.size() / per,
                                         lm.hparams().n_layers);
    const std::uint32_t taps[] = {lm.hparams().n_layers};
    std::vector<float> hidden(std::size_t{n} * E), tapped(hidden.size());
    ws.taps = taps;
    ws.tap_out = tapped;
    ws.deepstack_rows = p.image_rows;
    ws.deepstack_add = deepstack.first(k * per);
    const auto clear = [&] {
        ws.taps = {};
        ws.tap_out = {};
        ws.deepstack_rows = {};
        ws.deepstack_add = {};
    };
    try {
        lm.forward_batch(p.ids, cache, seq, ws, hidden, false, rows, p.pos,
                         true);
    } catch (...) {
        clear();
        cache.release(seq);
        throw;
    }
    clear();
    cache.release(seq);
    return {tapped.begin() + static_cast<std::ptrdiff_t>(p.drop * E),
            tapped.end()};
}

}  // namespace locus::image::qwen_image_21_text
