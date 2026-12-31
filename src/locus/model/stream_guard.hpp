#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "locus/gguf/gguf.hpp"
#include "locus/kv/paged_cache.hpp"
#include "locus/model/transformer.hpp"
#include "locus/tok/tokenizer.hpp"

/**
 * Qwen3Guard-Stream (i#1899): a qwen3 body whose final normed hidden
 * state of each token feeds two small heads instead of an LM head. The
 * query head judges a prompt at the last token of its user turn; the
 * response head judges a reply token by token, as it streams.
 *
 * The GGUF is a "qwen3" file (llama.cpp's layout, which
 * TransformerModel loads) plus these keys and tensors, written by
 * scripts/text/convert-qwen3guard-stream.py:
 * - guard.kind = "qwen3-guard-stream";
 * - guard.norm_epsilon: the heads' RMSNorm eps;
 * - guard.{response,query}.{risk,category}_labels: label names by
 *   index (risk 3: Safe, Unsafe, Controversial; category 8 for the
 *   response, 9 for the query);
 * - guard.{response,query}.{pre,norm,risk,category}.weight: pre is
 *   inner x n_embd, norm inner, risk and category labels x inner.
 */
namespace locus::model {

/** The value of guard.kind for this model. */
inline constexpr std::string_view kStreamGuardKind = "qwen3-guard-stream";

/**
 * @param g A GGUF.
 * @returns Whether it is a stream guard (guard.kind names it).
 */
bool is_stream_guard(const gguf::GgufFile& g);

/**
 * Refuses a stream guard GGUF where a chat model is loaded: its tied LM
 * head was never trained to write text.
 *
 * @param g The GGUF to load.
 * @param use What would load it ("locus-server"), for the message.
 * @throws gguf::Error when g is a stream guard.
 */
void refuse_stream_guard(const gguf::GgufFile& g, std::string_view use);

/** One head's verdict on one token. */
struct StreamVerdict {
    std::size_t risk = 0;    ///< index into the risk labels
    std::string risk_label;  ///< "Safe", "Unsafe" or "Controversial"
    float risk_prob = 0.0f;  ///< softmax probability of risk
    /** The category, only when the risk is not Safe (the model card
     *  reads it only then); empty and -1 when Safe. */
    std::string category_label;
    int category = -1;
    float category_prob = 0.0f;  ///< 0 when Safe

    /** @returns Whether the risk is Safe: index 0, which the loader
     *  checks is labeled "Safe". */
    bool safe() const { return risk == 0; }
};

/** One of the two heads: pre -> RMSNorm -> risk and category. */
class StreamGuardHead {
  public:
    /**
     * Loads guard.<which>.* from g.
     *
     * @param g The guard GGUF.
     * @param which "response" or "query".
     * @param n_embd The body's hidden size (pre's columns).
     * @throws gguf::Error on a missing key or tensor, a shape other
     *     than the converter's (inner 512, risk 3, category 8 for the
     *     response and 9 for the query), or label lists of other
     *     lengths; std::invalid_argument when risk label 0 is not
     *     "Safe".
     */
    StreamGuardHead(const gguf::GgufFile& g, std::string_view which,
                    std::uint32_t n_embd);

    /** Builds a head from values (tests). Shapes as the loader's. */
    StreamGuardHead(std::uint32_t n_embd, std::uint32_t inner, float eps,
                    std::vector<float> pre, std::vector<float> norm,
                    std::vector<float> risk, std::vector<float> category,
                    std::vector<std::string> risk_labels,
                    std::vector<std::string> category_labels);

    /**
     * The raw logits for one hidden state (as the reference's heads:
     * pre, RMSNorm in f32, then the two projections).
     *
     * @param hidden n_embd floats.
     * @param risk risk_labels().size() floats, written.
     * @param category category_labels().size() floats, written.
     */
    void logits(std::span<const float> hidden, std::span<float> risk,
                std::span<float> category) const;

    /** @returns The verdict for one hidden state (softmax, argmax). */
    StreamVerdict judge(std::span<const float> hidden) const;

    const std::vector<std::string>& risk_labels() const { return risk_lab_; }
    const std::vector<std::string>& category_labels() const {
        return cat_lab_;
    }

  private:
    void check() const;

    std::uint32_t n_embd_ = 0, inner_ = 0;
    float eps_ = 1e-6f;
    std::vector<float> pre_, norm_, risk_, cat_;
    std::vector<std::string> risk_lab_, cat_lab_;
};

/**
 * Both heads of a stream guard GGUF.
 */
struct StreamGuardHeads {
    StreamGuardHead response;
    StreamGuardHead query;

    /**
     * @param g The guard GGUF.
     * @param n_embd The body's hidden size.
     * @throws gguf::Error when g is not a stream guard (no guard.kind)
     *     or a head does not load.
     */
    static StreamGuardHeads load(const gguf::GgufFile& g,
                                 std::uint32_t n_embd);
};

/**
 * One stream: begin() takes the prompt up to and with its user turn's
 * <|im_end|> and gives the query verdict; each push() takes one reply
 * token and gives the response verdict on the reply so far. The KV
 * stays in the guard's own cache between calls. Not thread safe: one
 * stream at a time.
 */
class StreamGuard {
  public:
    /**
     * @param m The body, loaded from the guard GGUF, on a backend
     *     whose forward leaves the hidden state for embed() (CPU,
     *     CUDA, Metal; embed() refuses Vulkan). It must outlive the
     *     guard.
     * @param heads The heads of the same GGUF, copied (about 4 MB for
     *     the 0.6B), so a temporary may be passed.
     * @param n_blocks KV blocks of the guard's own cache.
     */
    StreamGuard(const TransformerModel& m, StreamGuardHeads heads,
                std::uint32_t n_blocks);
    ~StreamGuard();
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;

    /**
     * Starts a stream (dropping any earlier one).
     *
     * @param prompt The prompt's ids, ending at the user turn's
     *     <|im_end|>.
     * @returns The query head's verdict at its last token.
     * @throws std::invalid_argument on an empty prompt or past the
     *     model's context; std::runtime_error when the cache has no
     *     room. The stream is then ended.
     */
    StreamVerdict begin(std::span<const tok::TokenId> prompt);

    /**
     * @param token The next reply token.
     * @returns The response head's verdict at it.
     * @throws std::logic_error before begin(); std::invalid_argument
     *     past the model's context; std::runtime_error when the cache
     *     has no room. After a throw the stream is ended: a new one
     *     needs begin().
     */
    StreamVerdict push(tok::TokenId token);

    /** Ends the stream and frees its KV blocks. */
    void end();

    /** @returns The last token's hidden state (tests). */
    std::span<const float> hidden() const { return hidden_; }

  private:
    const TransformerModel& model_;
    StreamGuardHeads heads_;
    kv::PagedKvCache cache_;
    kv::PagedKvCache::Seq seq_;
    TransformerModel::Workspace ws_;
    std::vector<float> hidden_;
    bool open_ = false;
};

}  // namespace locus::model
