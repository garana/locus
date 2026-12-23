#include "locus/image/ideogram46_text.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "locus/kv/paged_cache.hpp"

namespace locus::image::ideogram46_text {

std::vector<tok::TokenId> prompt_ids(const tok::Tokenizer& tok,
                                     const std::string& prompt,
                                     bool generation_prompt) {
    if (prompt.empty()) {
        throw std::invalid_argument("ideogram46 text: empty prompt");
    }
    const std::string head = "<|im_start|>user\n";
    std::string text = head + prompt + "<|im_end|>\n";
    if (generation_prompt) text += "<|im_start|>assistant\n";
    // The client's text stays text: it cannot open a role (i#1128).
    const tok::TextRange user{head.size(), head.size() + prompt.size()};
    return tok.encode_literal(text, false, {&user, 1});
}

std::vector<float> embed(const model::TransformerModel& lm,
                         std::span<const tok::TokenId> ids,
                         std::span<const std::uint32_t> taps) {
    const auto n = static_cast<std::uint32_t>(ids.size());
    const std::uint32_t E = lm.hparams().n_embd;
    const auto nt = static_cast<std::uint32_t>(taps.size());
    if (n == 0 || nt == 0 || taps.front() == 0 ||
        taps.back() > lm.hparams().n_layers ||
        !std::is_sorted(taps.begin(), taps.end())) {
        throw std::invalid_argument(
            "ideogram46 text: ids, and non-decreasing taps from 1 to the "
            "model's layers");
    }
    // forward_batch takes each layer count once; a repeated tap reads
    // the same residual (the reference's [captured[i] for i in taps]).
    std::vector<std::uint32_t> uniq(taps.begin(), taps.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const auto nu = static_cast<std::uint32_t>(uniq.size());
    const std::uint32_t bt = lm.make_cache(1).geometry().block_tokens;
    auto cache = lm.make_cache((n + bt - 1) / bt);
    auto ws = lm.make_workspace();
    kv::PagedKvCache::Seq seq;
    if (!cache.ensure_capacity(seq, n)) {
        throw std::runtime_error("ideogram46 text: the KV cache is too small");
    }
    std::vector<float> hidden(std::size_t{n} * E),
        tapped(std::size_t{nu} * n * E);
    ws.taps = uniq;
    ws.tap_out = tapped;
    lm.forward_batch(ids, cache, seq, ws, hidden, false, {}, {}, true);
    ws.taps = {};
    ws.tap_out = {};
    cache.release(seq);
    // tapped is [tap][token][unit]; the reference's features are
    // [token][unit][tap].
    std::vector<float> out(std::size_t{n} * E * nt);
    for (std::uint32_t k = 0; k < nt; ++k) {
        const auto u = static_cast<std::size_t>(
            std::lower_bound(uniq.begin(), uniq.end(), taps[k]) -
            uniq.begin());
        for (std::uint32_t t = 0; t < n; ++t) {
            const float* src = tapped.data() + (u * n + t) * E;
            float* dst = out.data() + std::size_t{t} * E * nt + k;
            for (std::uint32_t e = 0; e < E; ++e) {
                dst[std::size_t{e} * nt] = src[e];
            }
        }
    }
    return out;
}

}  // namespace locus::image::ideogram46_text
