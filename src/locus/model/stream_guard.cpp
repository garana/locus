#include "locus/model/stream_guard.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "locus/image/tensor_read.hpp"

namespace locus::model {

namespace {

/** The converter's head sizes: inner 512, risk 3, category 8 / 9. */
constexpr std::uint32_t kInner = 512;
constexpr std::size_t kRisk = 3;

std::size_t categories_of(std::string_view which) {
    return which == "query" ? 9 : 8;
}

std::vector<std::string> labels(const gguf::GgufFile& g,
                                const std::string& key, std::size_t n) {
    const auto* arr = g.get_array(key);
    if (arr == nullptr || arr->size() != n) {
        throw gguf::Error("stream guard: " + key + " must hold " +
                          std::to_string(n) + " labels");
    }
    std::vector<std::string> out;
    out.reserve(n);
    for (const auto& v : *arr) {
        if (v.type != gguf::ValueType::kString || v.s.empty()) {
            throw gguf::Error("stream guard: " + key +
                              " must hold non-empty strings");
        }
        out.push_back(v.s);
    }
    return out;
}

/** A rows x cols matrix tensor (ne = [cols, rows]) as floats. */
std::vector<float> matrix(const gguf::GgufFile& g, const std::string& name,
                          std::uint32_t rows, std::uint32_t cols) {
    const gguf::TensorInfo* ti =
        image::require_tensor(g, "stream guard", name);
    if (ti->n_dims != 2 || ti->ne[0] != cols || ti->ne[1] != rows) {
        throw gguf::Error("stream guard: " + name + " is not " +
                          std::to_string(rows) + " x " +
                          std::to_string(cols));
    }
    return image::read_floats(g, "stream guard", name,
                              std::size_t{rows} * cols);
}

/** out[r] = sum_c w[r * cols + c] * x[c], summed in double. */
void matvec(std::span<const float> w, std::span<const float> x,
            std::span<float> out) {
    const std::size_t cols = x.size();
    for (std::size_t r = 0; r < out.size(); ++r) {
        const float* row = w.data() + r * cols;
        double s = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            s += double(row[c]) * x[c];
        }
        out[r] = static_cast<float>(s);
    }
}

/** @returns (argmax, its softmax probability) of x. */
std::pair<std::size_t, float> top(std::span<const float> x) {
    const auto it = std::max_element(x.begin(), x.end());
    const double m = *it;
    double sum = 0.0;
    for (const float v : x) {
        sum += std::exp(double(v) - m);
    }
    return {static_cast<std::size_t>(it - x.begin()),
            static_cast<float>(1.0 / sum)};
}

}  // namespace

bool is_stream_guard(const gguf::GgufFile& g) {
    const auto kind = g.get_string("guard.kind");
    return kind && *kind == kStreamGuardKind;
}

void refuse_stream_guard(const gguf::GgufFile& g, std::string_view use) {
    if (is_stream_guard(g)) {
        throw gguf::Error(std::string(use) +
                          ": this GGUF is a Qwen3Guard-Stream guard "
                          "(guard.kind " + std::string(kStreamGuardKind) +
                          "); it judges text and does not write it, so "
                          "it does not load as a chat model");
    }
}

StreamGuardHead::StreamGuardHead(const gguf::GgufFile& g,
                                 std::string_view which,
                                 std::uint32_t n_embd)
    : n_embd_(n_embd), inner_(kInner) {
    const std::string p = "guard." + std::string(which) + ".";
    const gguf::Value* eps = g.find("guard.norm_epsilon");
    if (eps == nullptr || eps->type != gguf::ValueType::kFloat32 ||
        !(eps->f > 0.0) || !std::isfinite(eps->f)) {
        throw gguf::Error(
            "stream guard: guard.norm_epsilon must be a positive f32");
    }
    eps_ = static_cast<float>(eps->f);
    const std::size_t nc = categories_of(which);
    risk_lab_ = labels(g, p + "risk_labels", kRisk);
    cat_lab_ = labels(g, p + "category_labels", nc);
    pre_ = matrix(g, p + "pre.weight", kInner, n_embd);
    const gguf::TensorInfo* norm =
        image::require_tensor(g, "stream guard", p + "norm.weight");
    if (norm->n_dims != 1 || norm->ne[0] != kInner) {
        throw gguf::Error("stream guard: " + p + "norm.weight is not " +
                          std::to_string(kInner) + " values");
    }
    norm_ = image::read_floats(g, "stream guard", p + "norm.weight", kInner);
    risk_ = matrix(g, p + "risk.weight", kRisk, kInner);
    cat_ = matrix(g, p + "category.weight",
                  static_cast<std::uint32_t>(nc), kInner);
    check();
}

StreamGuardHead::StreamGuardHead(std::uint32_t n_embd, std::uint32_t inner,
                                 float eps, std::vector<float> pre,
                                 std::vector<float> norm,
                                 std::vector<float> risk,
                                 std::vector<float> category,
                                 std::vector<std::string> risk_labels,
                                 std::vector<std::string> category_labels)
    : n_embd_(n_embd),
      inner_(inner),
      eps_(eps),
      pre_(std::move(pre)),
      norm_(std::move(norm)),
      risk_(std::move(risk)),
      cat_(std::move(category)),
      risk_lab_(std::move(risk_labels)),
      cat_lab_(std::move(category_labels)) {
    check();
}

void StreamGuardHead::check() const {
    if (n_embd_ == 0 || inner_ == 0 || risk_lab_.empty() ||
        cat_lab_.empty() ||
        pre_.size() != std::size_t{inner_} * n_embd_ ||
        norm_.size() != inner_ ||
        risk_.size() != risk_lab_.size() * inner_ ||
        cat_.size() != cat_lab_.size() * inner_) {
        throw std::invalid_argument("stream guard: head shapes disagree");
    }
    // safe() reads index 0: a converter with another order or name
    // fails here, not as every verdict unsafe.
    if (risk_lab_[0] != "Safe") {
        throw std::invalid_argument(
            "stream guard: risk label 0 must be \"Safe\", not \"" +
            risk_lab_[0] + "\"");
    }
}

void StreamGuardHead::logits(std::span<const float> hidden,
                             std::span<float> risk,
                             std::span<float> category) const {
    if (hidden.size() != n_embd_ || risk.size() != risk_lab_.size() ||
        category.size() != cat_lab_.size()) {
        throw std::invalid_argument("stream guard: wrong span sizes");
    }
    std::vector<float> y(inner_);
    matvec(pre_, hidden, y);
    // Qwen3RMSNorm: in f32, x / sqrt(mean(x^2) + eps), times the weight.
    // A bf16 reference casts back to bf16 before the weight multiply;
    // locus keeps f32 (and sums in double) on purpose: the golden
    // compares labels, not bits.
    double ss = 0.0;
    for (const float v : y) {
        ss += double(v) * v;
    }
    const float inv = static_cast<float>(
        1.0 / std::sqrt(ss / double(inner_) + double(eps_)));
    for (std::uint32_t i = 0; i < inner_; ++i) {
        y[i] = y[i] * inv * norm_[i];
    }
    matvec(risk_, y, risk);
    matvec(cat_, y, category);
}

StreamVerdict StreamGuardHead::judge(std::span<const float> hidden) const {
    std::vector<float> r(risk_lab_.size()), c(cat_lab_.size());
    logits(hidden, r, c);
    StreamVerdict v;
    const auto [ri, rp] = top(r);
    v.risk = ri;
    v.risk_label = risk_lab_[ri];
    v.risk_prob = rp;
    if (!v.safe()) {
        const auto [ci, cp] = top(c);
        v.category = static_cast<int>(ci);
        v.category_label = cat_lab_[ci];
        v.category_prob = cp;
    }
    return v;
}

StreamGuardHeads StreamGuardHeads::load(const gguf::GgufFile& g,
                                        std::uint32_t n_embd) {
    if (!is_stream_guard(g)) {
        throw gguf::Error(
            "stream guard: this GGUF has no guard.kind \"" +
            std::string(kStreamGuardKind) +
            "\" (a plain qwen3 file, or not converted with "
            "scripts/text/convert-qwen3guard-stream.py)");
    }
    return StreamGuardHeads{StreamGuardHead(g, "response", n_embd),
                            StreamGuardHead(g, "query", n_embd)};
}

StreamGuard::StreamGuard(const TransformerModel& m, StreamGuardHeads heads,
                         std::uint32_t n_blocks)
    : model_(m),
      heads_(std::move(heads)),
      cache_(m.make_cache(n_blocks)),
      ws_(m.make_workspace()),
      hidden_(m.hparams().n_embd) {}

StreamGuard::~StreamGuard() { end(); }

StreamVerdict StreamGuard::begin(std::span<const tok::TokenId> prompt) {
    end();
    if (prompt.empty()) {
        throw std::invalid_argument("stream guard: empty prompt");
    }
    open_ = true;
    try {
        model_.embed(prompt, cache_, seq_, ws_, hidden_, {}, true);
    } catch (...) {
        end();
        throw;
    }
    return heads_.query.judge(hidden_);
}

StreamVerdict StreamGuard::push(tok::TokenId token) {
    if (!open_) {
        throw std::logic_error("stream guard: push before begin");
    }
    try {
        model_.embed({&token, 1}, cache_, seq_, ws_, hidden_, {}, true);
    } catch (...) {
        end();  // a partial step leaves the sequence unusable
        throw;
    }
    return heads_.response.judge(hidden_);
}

void StreamGuard::end() {
    if (open_) {
        cache_.release(seq_);
        seq_ = {};
        open_ = false;
    }
}

}  // namespace locus::model
