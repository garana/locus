#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "locus/gguf/gguf.hpp"
#include "locus/tok/tokenizer.hpp"

namespace locus::tok {

/** The vocab facts that llama.cpp's EOG set reads. */
struct EogInput {
    /** Token texts, by id. */
    std::vector<std::string> tokens;
    /** TokenType per id; empty: all normal. */
    std::vector<std::int32_t> types;
    /** tokenizer.ggml.pre ("" when absent). */
    std::string pre;
    /** The EOS id the tokenizer uses; -1: none. */
    TokenId eos = -1;
    /** The eot and eom id keys, when the GGUF has them. */
    std::optional<TokenId> eot;
    std::optional<TokenId> eom;
    /** The FIM pad, repo and file_sep id keys, when the GGUF has them. */
    std::optional<TokenId> fim_pad;
    std::optional<TokenId> fim_rep;
    std::optional<TokenId> fim_sep;
};

/**
 * The ids that end generation, as llama.cpp's EOG set (llama-vocab.cpp
 * 3592-3729 at 6ea86e8416): the FIM pad, repo and file_sep ids (the
 * key, else the first name of each list that the vocab holds); every
 * token whose text is in llama.cpp's end list (`</s>`
 * only as a control token; `<|user|>` and `<|observation|>` for the
 * flint pre); the EOS, eot and eom ids; then `<|end|>`
 * taken out when the set also holds `<|return|>` and `<|call|>`
 * (gpt-oss) or `<|calls|>` and `<|flush|>` (solar-open).
 *
 * @param in The vocab; a name held by several ids maps to the last
 *     one, as llama.cpp's token_to_id.
 * @returns Sorted unique ids, all in range.
 */
std::vector<TokenId> eog_ids(const EogInput& in);

/**
 * eog_ids() from a GGUF's tokenizer keys.
 *
 * @param g The model file.
 * @param eos The EOS id the tokenizer took (it may come from a default,
 *     not the key); -1: none.
 * @returns Sorted unique ids; empty when the file has no token list.
 */
std::vector<TokenId> eog_ids_from_gguf(const gguf::GgufFile& g,
                                       TokenId eos);

}  // namespace locus::tok
