#include "locus/image/flux2_text.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace locus::image::flux2_text {

std::vector<tok::TokenId> prompt_ids(const tok::Tokenizer& tok,
                                     std::string_view text,
                                     std::uint32_t max_length) {
    const std::string head = "<|im_start|>user\n";
    const std::string all = head + std::string(text) +
                            "<|im_end|>\n<|im_start|>assistant\n"
                            "<think>\n\n</think>\n\n";
    const tok::TextRange user{head.size(), head.size() + text.size()};
    auto ids = tok.encode_literal(all, false, {&user, 1});
    if (ids.size() > max_length) ids.resize(max_length);
    return ids;
}

std::vector<tok::TokenId> dev_prompt_ids(const tok::Tokenizer& tok,
                                         std::string_view text,
                                         std::uint32_t max_length) {
    // One left-to-right pass, as format_input's str.replace: "[IM[IMG]G]"
    // leaves "[IMG]" there too, and it is encoded as text below.
    std::string user(text);
    constexpr std::string_view kImg = "[IMG]";
    for (auto at = user.find(kImg); at != std::string::npos;
         at = user.find(kImg, at)) {
        user.erase(at, kImg.size());
    }
    const std::string head = "<s>[SYSTEM_PROMPT]" +
                             std::string(kDevSystemMessage) +
                             "[/SYSTEM_PROMPT][INST]";
    const std::string all = head + user + "[/INST]";
    const tok::TextRange range{head.size(), head.size() + user.size()};
    auto ids = tok.encode_literal(all, false, {&range, 1});
    if (ids.size() > max_length) ids.resize(max_length);
    return ids;
}

std::vector<float> embed(const model::TransformerModel& lm,
                         std::span<const tok::TokenId> ids, tok::TokenId pad,
                         std::uint32_t max_length,
                         std::span<const std::uint32_t> taps,
                         Padding padding) {
    const auto n = static_cast<std::uint32_t>(ids.size());
    const std::uint32_t E = lm.hparams().n_embd;
    const auto nt = static_cast<std::uint32_t>(taps.size());
    if (n < 2 || n > max_length || nt == 0) {
        throw std::invalid_argument(
            "flux2 text: 2 to max_length ids and at least one tap");
    }
    // Blocks for max_length positions, at the cache's block size.
    const std::uint32_t bt = lm.make_cache(1).geometry().block_tokens;
    auto cache = lm.make_cache((max_length + bt - 1) / bt);
    auto ws = lm.make_workspace();
    kv::PagedKvCache::Seq seq;
    if (!cache.ensure_capacity(seq, max_length)) {
        throw std::runtime_error("flux2 text: the KV cache is too small");
    }
    std::vector<float> out(std::size_t{max_length} * nt * E);
    // One chunk's taps into its rows of out: token t of the chunk is row
    // row0 + t, its taps side by side.
    const auto run = [&](std::span<const tok::TokenId> chunk,
                         std::uint32_t row0, model::ChunkAttend how) {
        const auto m = static_cast<std::uint32_t>(chunk.size());
        std::vector<float> hidden(std::size_t{m} * E),
            tapped(std::size_t{nt} * m * E);
        ws.taps = taps;
        ws.tap_out = tapped;
        lm.forward_batch(chunk, cache, seq, ws, hidden, false, {}, {}, true,
                         how);
        ws.taps = {};
        ws.tap_out = {};
        for (std::uint32_t k = 0; k < nt; ++k) {
            for (std::uint32_t t = 0; t < m; ++t) {
                const float* src =
                    tapped.data() + (std::size_t{k} * m + t) * E;
                std::copy_n(src, E,
                            out.data() +
                                (std::size_t{row0 + t} * nt + k) * E);
            }
        }
    };
    if (padding == Padding::kLeft) {
        const std::uint32_t n_pad = max_length - n;
        run(ids, n_pad, model::ChunkAttend::kCausal);
        if (n_pad > 0) {
            // A pad row sees no key: its taps are a lone pad token's, on
            // a fresh sequence, copied to every pad row.
            cache.release(seq);
            if (!cache.ensure_capacity(seq, 1)) {
                throw std::runtime_error(
                    "flux2 text: the KV cache is too small");
            }
            run({&pad, 1}, 0, model::ChunkAttend::kCausal);
            const std::size_t row = std::size_t{nt} * E;
            for (std::uint32_t r = 1; r < n_pad; ++r) {
                std::copy_n(out.data(), row, out.data() + r * row);
            }
        }
        cache.release(seq);
        return out;
    }
    run(ids, 0, model::ChunkAttend::kCausal);
    if (n < max_length) {
        // The padding: masked as keys, so each pad sees the prompt only.
        const std::vector<tok::TokenId> pads(max_length - n, pad);
        run(pads, n, model::ChunkAttend::kPrefix);
    }
    cache.release(seq);
    return out;
}

}  // namespace locus::image::flux2_text
