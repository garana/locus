#include "locus/tok/eog.hpp"

#include <algorithm>
#include <array>
#include <string_view>
#include <unordered_map>

namespace locus::tok {

namespace {

// llama-vocab.cpp 3514-3563 at 6ea86e8416: with no FIM id key, a token
// of each list is the FIM id. llama.cpp takes the first one met in its
// token_to_id (an unordered_map, so hash order); locus takes the first
// name in list order. They differ only for a vocab with two names of one
// list; no known GGUF has that.
constexpr std::array<std::string_view, 5> kFimPad = {
    "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"};
constexpr std::array<std::string_view, 5> kFimRep = {
    "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"};
constexpr std::array<std::string_view, 2> kFimSep = {
    "<|file_sep|>", "<|plamo:file_separator|>"};

// llama-vocab.cpp 3611-3636: a token with one of these texts ends
// generation (`</s>` and the flint names have their own rules).
constexpr std::array<std::string_view, 23> kEogNames = {
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
    "[e~[",
    "<|ifm|im_end|>",
};

template <std::size_t N>
bool in(const std::array<std::string_view, N>& a, std::string_view s) {
    return !s.empty() && std::find(a.begin(), a.end(), s) != a.end();
}

}  // namespace

std::vector<TokenId> eog_ids(const EogInput& in_) {
    const auto n = static_cast<TokenId>(in_.tokens.size());
    const auto ok = [n](TokenId id) { return id >= 0 && id < n; };
    // token_to_id: a name maps to its last id.
    std::unordered_map<std::string_view, TokenId> by_name;
    for (TokenId i = 0; i < n; ++i) {
        by_name[in_.tokens[static_cast<std::size_t>(i)]] = i;
    }
    const auto type_of = [&](TokenId id) {
        const auto k = static_cast<std::size_t>(id);
        return k < in_.types.size()
                   ? static_cast<TokenType>(in_.types[k])
                   : TokenType::kNormal;
    };

    std::vector<TokenId> out;
    // The FIM id: its key when in range (3302-3305), else the list scan.
    const auto fim = [&](const std::optional<TokenId>& key,
                         const auto& names) {
        if (key && ok(*key)) {
            out.push_back(*key);
            return;
        }
        for (const std::string_view name : names) {
            if (const auto it = by_name.find(name); it != by_name.end()) {
                out.push_back(it->second);
                return;
            }
        }
    };
    fim(in_.fim_pad, kFimPad);
    fim(in_.fim_rep, kFimRep);
    fim(in_.fim_sep, kFimSep);
    const bool flint = in_.pre == "flint";
    for (const auto& [name, id] : by_name) {
        if (in(kEogNames, name) ||
            (name == "</s>" && type_of(id) == TokenType::kControl) ||
            (flint && (name == "<|user|>" || name == "<|observation|>"))) {
            out.push_back(id);
        }
    }
    // The EOS, eot and eom ids (3671-3685; so soprano's own EOS rule at
    // 3667 adds nothing more). The EOT and EOM name scans (3407-3446)
    // find only names already in kEogNames.
    for (const std::optional<TokenId> id :
         {std::optional<TokenId>(in_.eos), in_.eot, in_.eom}) {
        if (id && ok(*id)) {
            out.push_back(*id);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());

    // 3687-3729: gpt-oss and solar-open end a turn at <|end|>, not the
    // reply; it leaves the set when the set holds both of their markers.
    bool has_return = false, has_call = false, has_flush = false;
    TokenId end_id = -1;
    for (const TokenId id : out) {
        const std::string& t = in_.tokens[static_cast<std::size_t>(id)];
        if (t == "<|return|>") {
            has_return = true;
        } else if (t == "<|call|>" || t == "<|calls|>") {
            has_call = true;
        } else if (t == "<|flush|>") {
            has_flush = true;
        } else if (t == "<|end|>") {
            end_id = id;
        }
    }
    if (end_id >= 0 && has_call && (has_return || has_flush)) {
        out.erase(std::find(out.begin(), out.end(), end_id));
    }
    return out;
}

std::vector<TokenId> eog_ids_from_gguf(const gguf::GgufFile& g,
                                       TokenId eos) {
    const auto* tokens = g.get_array("tokenizer.ggml.tokens");
    if (tokens == nullptr) {
        return {};
    }
    EogInput in_;
    in_.tokens.reserve(tokens->size());
    for (const auto& v : *tokens) {
        in_.tokens.push_back(v.type == gguf::ValueType::kString ? v.s : "");
    }
    if (const auto* types = g.get_array("tokenizer.ggml.token_type")) {
        for (const auto& v : *types) {
            in_.types.push_back(static_cast<std::int32_t>(v.i));
        }
    }
    if (const auto pre = g.get_string("tokenizer.ggml.pre")) {
        in_.pre = std::string(*pre);
    }
    in_.eos = eos;
    const auto key = [&](std::string_view k) -> std::optional<TokenId> {
        const auto v = g.get_uint(k);
        if (!v || *v > static_cast<std::uint64_t>(INT32_MAX)) {
            return std::nullopt;
        }
        return static_cast<TokenId>(*v);
    };
    in_.eot = key("tokenizer.ggml.eot_token_id");
    in_.eom = key("tokenizer.ggml.eom_token_id");
    in_.fim_pad = key("tokenizer.ggml.fim_pad_token_id");
    in_.fim_rep = key("tokenizer.ggml.fim_rep_token_id");
    in_.fim_sep = key("tokenizer.ggml.fim_sep_token_id");
    return eog_ids(in_);
}

}  // namespace locus::tok
