#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <vector>

#include "catch_amalgamated.hpp"
#include "locus/model/sampling.hpp"
#include "locus/model/transformer.hpp"

using locus::model::sample;
using locus::model::SamplingParams;
using locus::tok::TokenId;

namespace {
std::mt19937_64 rng(123);
std::vector<TokenId> none;

/** Test constraint that only permits a fixed set of token ids. */
struct AllowSet : locus::model::TokenConstraint {
    std::set<TokenId> ok;
    bool allows(TokenId t) const override {
        return ok.count(t) > 0;
    }
    void commit(TokenId) override {}
};

/** The plain greedy loop argmax replaced (i#1332): its reference. */
TokenId argmax_loop(std::span<const float> x) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < x.size(); ++i) {
        if (x[i] > x[best]) {
            best = i;
        }
    }
    return static_cast<TokenId>(best);
}
}  // namespace

// i#1332: the vectorized argmax gives the plain loop's index on random,
// tied, signed-zero and NaN logits, at every length around its 16-lane
// blocks and at Llama's vocabulary size.
TEST_CASE("argmax matches the plain loop", "[sampling]") {
    using locus::model::argmax;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::uniform_real_distribution<float> d(-10.0f, 10.0f);
    std::uniform_int_distribution<int> small(-2, 2);
    std::vector<std::size_t> sizes;
    for (std::size_t n = 1; n <= 40; ++n) {
        sizes.push_back(n);
    }
    sizes.push_back(128256);
    for (const std::size_t n : sizes) {
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<float> x(n);
            // Half the trials from a few values, so ties are common.
            for (auto& v : x) {
                v = trial % 2 == 0 ? d(rng) : float(small(rng));
            }
            if (trial % 5 == 1) {
                x[rng() % n] = nan;
            }
            if (trial % 5 == 2) {
                x[0] = nan;
            }
            if (trial % 5 == 3) {
                for (auto& v : x) {
                    v = (rng() & 1) != 0 ? 0.0f : -0.0f;
                }
            }
            if (trial % 7 == 4) {
                x[rng() % n] = -inf;
                x[rng() % n] = inf;
            }
            INFO("n " << n << " trial " << trial);
            REQUIRE(argmax(x) == argmax_loop(x));
        }
    }
    CHECK(argmax(std::vector<float>{}) == 0);
}

// i#173: the radix sort must give exactly std::stable_sort's order
// (descending logit, ties in input order), including negatives, -0 and
// +0, infinities and many exact ties.
TEST_CASE("sort_by_logit_desc matches a stable descending sort",
          "[sampling]") {
    std::mt19937 g(5);
    std::uniform_int_distribution<int> coarse(-6, 6);  // forces ties
    std::normal_distribution<float> fine(0.0f, 4.0f);
    for (const std::size_t n : {std::size_t{0}, std::size_t{1},
                                std::size_t{7}, std::size_t{156940}}) {
        INFO("n " << n);
        std::vector<std::pair<float, std::uint32_t>> cand(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            float v = i % 3 == 0 ? static_cast<float>(coarse(g)) : fine(g);
            if (i % 101 == 5) v = -0.0f;
            if (i % 101 == 6) v = 0.0f;
            if (i % 997 == 7) v = -std::numeric_limits<float>::infinity();
            if (i % 997 == 8) v = std::numeric_limits<float>::infinity();
            cand[i] = {v, i};
        }
        auto ref = cand;
        // -0 sorts below +0 in the radix order; compare that way too.
        std::stable_sort(ref.begin(), ref.end(),
                         [](const auto& a, const auto& b) {
                             if (a.first != b.first) return a.first > b.first;
                             return !std::signbit(a.first) &&
                                    std::signbit(b.first);
                         });
        locus::model::sort_by_logit_desc(cand);
        REQUIRE(cand == ref);
    }
}

TEST_CASE("default sampling is greedy (argmax)", "[sampling]") {
    std::vector<float> logits{1.0f, 3.0f, 2.0f, 0.5f};
    SamplingParams p;  // temperature 0 -> greedy
    REQUIRE(sample(logits, p, none, rng) == 1);
}

// i#180: a float denormal temperature made 1 / T inf and the top
// weight NaN, which picked the LEAST likely token every time. Below
// kMinTemperature the sampler is greedy instead. i#192: so is NaN
// (driver_main --temp nan), which failed the same way.
TEST_CASE("a near-zero temperature is greedy", "[sampling]") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const float t : {1e-45f, 1e-40f, 2e-39f, 1e-38f, 1e-7f, nan,
                          -nan}) {
        INFO("temperature " << t);
        SamplingParams p;
        p.temperature = t;
        REQUIRE(locus::model::is_greedy(p));
        for (int seed = 0; seed < 20; ++seed) {
            std::vector<float> logits{5.0f, 1.0f, 0.5f, -2.0f};
            std::mt19937_64 r(seed);
            REQUIRE(sample(logits, p, none, r) == 0);
        }
    }
    SamplingParams p;
    p.temperature = locus::model::kMinTemperature;
    REQUIRE_FALSE(locus::model::is_greedy(p));
}

TEST_CASE("repeat_penalty can shift the argmax", "[sampling]") {
    std::vector<float> logits{5.0f, 4.9f};
    std::vector<TokenId> hist{0};
    SamplingParams p;
    p.repeat_penalty = 10.0f;  // token 0: 5.0 -> 0.5
    REQUIRE(sample(logits, p, hist, rng) == 1);
}

TEST_CASE("frequency/presence penalties count history",
          "[sampling]") {
    std::vector<float> logits{5.0f, 4.0f};
    std::vector<TokenId> hist{0, 0, 0};  // token 0 thrice
    SamplingParams p;
    p.frequency_penalty = 1.0f;  // 5.0 - 1*3 = 2.0 < 4.0
    REQUIRE(sample(logits, p, hist, rng) == 1);
}

TEST_CASE("top_k=1 selects the max even with temperature",
          "[sampling]") {
    std::vector<float> logits{0.1f, 0.2f, 5.0f, 0.3f};
    SamplingParams p;
    p.temperature = 1.5f;
    p.top_k = 1;
    for (int i = 0; i < 20; ++i) {
        std::vector<float> l = logits;
        REQUIRE(sample(l, p, none, rng) == 2);
    }
}

TEST_CASE("same seed is reproducible", "[sampling]") {
    const std::vector<float> logits{1.0f, 1.0f, 1.0f, 1.0f};
    SamplingParams p;
    p.temperature = 1.0f;
    std::mt19937_64 a(42), b(42);
    for (int i = 0; i < 16; ++i) {
        std::vector<float> la = logits, lb = logits;
        REQUIRE(sample(la, p, none, a) ==
                sample(lb, p, none, b));
    }
}

TEST_CASE("a constraint restricts the choice", "[sampling]") {
    AllowSet c;
    c.ok = {2, 3};  // token 0 has the top logit but is disallowed
    SECTION("greedy picks the highest-logit allowed token") {
        std::vector<float> logits{5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
        SamplingParams p;  // greedy
        REQUIRE(sample(logits, p, none, rng, &c) == 2);
    }
    SECTION("sampling only draws allowed tokens") {
        SamplingParams p;
        p.temperature = 1.0f;
        for (int i = 0; i < 30; ++i) {
            std::vector<float> l{5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
            const TokenId t = sample(l, p, none, rng, &c);
            REQUIRE(c.ok.count(t) == 1);
        }
    }
}

TEST_CASE("a dominant logit is always chosen under temperature",
          "[sampling]") {
    SamplingParams p;
    p.temperature = 1.0f;
    for (int i = 0; i < 50; ++i) {
        std::vector<float> l{0.0f, 40.0f, 0.0f};  // token 1 wins
        REQUIRE(sample(l, p, none, rng) == 1);
    }
}

TEST_CASE("logprobs_from reports a normalized distribution",
          "[sampling]") {
    // Three logits; check log-softmax values and top ordering.
    std::vector<float> l{1.0f, 2.0f, 3.0f};
    float chosen_lp = 0.0f;
    std::vector<locus::model::TokenLogprob> top;
    locus::model::logprobs_from(l, /*chosen=*/2, /*n_top=*/3,
                                chosen_lp, top);

    // Sum of probabilities over the vocab must be ~1.
    double psum = 0.0;
    for (const auto& t : top) {
        psum += std::exp(static_cast<double>(t.logprob));
    }
    REQUIRE(psum == Catch::Approx(1.0).margin(1e-5));

    // Highest logit (token 2) is first and matches chosen_lp.
    REQUIRE(top.size() == 3);
    REQUIRE(top[0].token == 2);
    REQUIRE(top[1].token == 1);
    REQUIRE(top[2].token == 0);
    REQUIRE(top[0].logprob == Catch::Approx(chosen_lp));
    // All log-probabilities are <= 0.
    for (const auto& t : top) {
        REQUIRE(t.logprob <= 0.0f);
    }

    // n_top clamps and chosen logprob is independent of n_top.
    std::vector<locus::model::TokenLogprob> one;
    float lp2 = 0.0f;
    locus::model::logprobs_from(l, /*chosen=*/0, /*n_top=*/1, lp2,
                                one);
    REQUIRE(one.size() == 1);
    REQUIRE(one[0].token == 2);
    REQUIRE(lp2 < chosen_lp);  // token 0 less likely than token 2
}

TEST_CASE("sample skips -inf rows exactly", "[sampling]") {
    // Speech computes only the audio band of the head and fills the
    // rest with -inf. Sampling the masked vector must draw the same
    // token as sampling the band alone, for every seed, and never a
    // masked row.
    constexpr std::uint32_t kV = 2000, kLo = 700, kHi = 1300;
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> band(kHi - kLo);
    for (auto& v : band) v = nd(g);
    const float ninf = -std::numeric_limits<float>::infinity();
    for (const float top_p : {1.0f, 0.8f}) {
        SamplingParams p;
        p.temperature = 0.6f;
        p.top_p = top_p;
        for (std::uint64_t seed = 1; seed <= 200; ++seed) {
            std::vector<float> full(kV, ninf);
            std::copy(band.begin(), band.end(), full.begin() + kLo);
            std::vector<float> part = band;
            std::mt19937_64 r1(seed), r2(seed);
            const auto a = sample(full, p, {}, r1);
            const auto b = sample(part, p, {}, r2);
            INFO("top_p " << top_p << " seed " << seed);
            REQUIRE(a == static_cast<TokenId>(b + kLo));
        }
    }
}
