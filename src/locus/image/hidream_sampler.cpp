#include "locus/image/hidream_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "locus/image/pixart_pipeline.hpp"

namespace locus::image {

namespace {

/** x rounded to BF16 (nearest, ties to even), as torch's .to(bf16). */
float bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return x;  // inf / nan
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/** lambda = log(alpha) - log(sigma), alpha = 1 - sigma, in float32. */
float lambda_of(float sigma) {
    return std::log(1.0f - sigma) - std::log(sigma);
}

/**
 * The 2 x 2 system R x = b with R = [[1, 1], [rk, 1]], as LAPACK's sgesv
 * (torch.linalg.solve) works it in float32: LU with partial pivoting,
 * the column scaled by the pivot's reciprocal, then the two triangular
 * solves.
 */
void solve2(float rk, const float b[2], float x[2]) {
    float a[2][2] = {{1.0f, 1.0f}, {rk, 1.0f}};
    float y[2] = {b[0], b[1]};
    if (std::fabs(a[1][0]) > std::fabs(a[0][0])) {
        std::swap(a[0], a[1]);
        std::swap(y[0], y[1]);
    }
    const float l = a[1][0] * (1.0f / a[0][0]);
    const float u11 = a[1][1] - l * a[0][1];
    y[1] -= l * y[0];
    x[1] = y[1] / u11;
    x[0] = (y[0] - x[1] * a[0][1]) / a[0][0];
}

/** The bh2 coefficients for order 1 or 2: h_phi_1 and B_h (both
 * expm1(-h)), and b[0 .. order - 1]. */
void coefficients(float h, std::uint32_t order, float& h_phi_1, float& b_h,
                  float b[2]) {
    const float hh = -h;
    h_phi_1 = std::expm1(hh);
    b_h = std::expm1(hh);
    float h_phi_k = h_phi_1 / hh - 1.0f;
    float fact = 1.0f;
    for (std::uint32_t i = 1; i <= order; ++i) {
        b[i - 1] = h_phi_k * fact / b_h;
        fact *= static_cast<float>(i + 1);
        h_phi_k = h_phi_k / hh - 1.0f / fact;
    }
}

}  // namespace

HiDreamUniPC::HiDreamUniPC(std::uint32_t steps, float shift) {
    if (steps == 0 || !(shift > 0.0f)) {
        throw std::invalid_argument("hidream: steps >= 1, shift > 0");
    }
    // The training schedule's first sigma: 1 - 1 / 1000 in double, then
    // float32, shifted in float32 (the scheduler's __init__).
    const auto s0 = static_cast<float>(1.0 - 1.0 / 1000.0);
    const float smax = shift * s0 / (1.0f + (shift - 1.0f) * s0);
    // set_timesteps: numpy linspace (i * step + start) and the shift, in
    // double; the training schedule's last sigma is 0.
    const double start = smax;
    const double step = (0.0 - start) / steps;
    const double sh = shift;
    sigmas_.resize(steps + 1);
    steps_.resize(steps);
    for (std::uint32_t i = 0; i < steps; ++i) {
        const double s = i == 0 ? start : i * step + start;
        const double v = sh * s / (1.0 + (sh - 1.0) * s);
        sigmas_[i] = static_cast<float>(v);
        steps_[i] = static_cast<std::int32_t>(v * 1000.0);
    }
    sigmas_[steps] = 0.0f;
}

void HiDreamUniPC::step(std::span<const float> mo, std::span<float> x) {
    const auto n_steps = static_cast<std::uint32_t>(steps_.size());
    if (k_ >= n_steps) {
        throw std::logic_error("hidream: the schedule is done");
    }
    if (mo.size() != x.size()) {
        throw std::invalid_argument("hidream: step sizes differ");
    }
    const std::size_t n = x.size();
    const std::uint32_t k = k_;
    // convert_model_output: x0 = sample - sigma * v.
    std::vector<float> x0(n);
    const float sk = sigmas_[k];
    for (std::size_t i = 0; i < n; ++i) {
        x0[i] = x[i] - sk * mo[i];
    }

    if (k > 0 && !last_.empty()) {
        // multistep_uni_c_bh_update at order order_: m0 = the last x0,
        // m1 = the one before; x = last_sample; this_sample = x.
        const float st = sigmas_[k], ss = sigmas_[k - 1];
        const float at = 1.0f - st;
        const float lt = lambda_of(st), ls = lambda_of(ss);
        const float h = lt - ls;
        float rk = 0.0f;
        if (order_ == 2) {
            rk = (lambda_of(sigmas_[k - 2]) - ls) / h;
        }
        float h_phi_1, b_h, b[2];
        coefficients(h, order_, h_phi_1, b_h, b);
        float rho[2] = {0.5f, 0.0f};
        float rho_last = 0.5f;
        if (order_ == 2) {
            solve2(rk, b, rho);
            rho_last = rho[1];
        }
        const float ratio = st / ss;
        const float a_phi = at * h_phi_1;
        const float a_bh = at * b_h;
        for (std::size_t i = 0; i < n; ++i) {
            const float base = ratio * last_[i] - a_phi * m0_[i];
            float corr = 0.0f;
            if (order_ == 2) {
                corr = rho[0] * ((m1_[i] - m0_[i]) / rk);
            }
            const float d1t = x0[i] - m0_[i];
            x[i] = base - a_bh * (corr + rho_last * d1t);
        }
    }

    // The model outputs move down; the new x0 becomes m0.
    m1_ = std::move(m0_);
    m0_ = std::move(x0);
    const std::uint32_t cap = std::min<std::uint32_t>(2, n_steps - k);
    order_ = std::min(cap, lower_ + 1);
    last_.assign(x.begin(), x.end());

    // multistep_uni_p_bh_update at order order_.
    const float st = sigmas_[k + 1], ss = sigmas_[k];
    const float at = 1.0f - st;
    const float lt = std::log(at) - std::log(st);  // +inf at sigma 0
    const float ls = lambda_of(ss);
    const float h = lt - ls;
    float rk = 0.0f;
    if (order_ == 2) {
        rk = (lambda_of(sigmas_[k - 1]) - ls) / h;
    }
    float h_phi_1, b_h, b[2];
    coefficients(h, order_, h_phi_1, b_h, b);
    const float ratio = st / ss;
    const float a_phi = at * h_phi_1;
    const float a_bh = at * b_h;
    for (std::size_t i = 0; i < n; ++i) {
        const float base = ratio * last_[i] - a_phi * m0_[i];
        if (order_ == 2) {
            const float pred = 0.5f * ((m1_[i] - m0_[i]) / rk);
            x[i] = base - a_bh * pred;
        } else {
            x[i] = base;
        }
    }
    if (lower_ < 2) ++lower_;
    ++k_;
}

std::vector<std::uint8_t> hidream_to_rgb(std::span<const float> z,
                                         std::uint32_t gh, std::uint32_t gw,
                                         std::uint32_t patch) {
    const std::uint32_t pp = patch * patch;
    if (z.size() != std::size_t{gh} * gw * 3 * pp) {
        throw std::invalid_argument("hidream: patches do not fit the grid");
    }
    const std::uint32_t w = gw * patch;
    std::vector<std::uint8_t> rgb(std::size_t{gh} * patch * w * 3);
    for (std::uint32_t r = 0; r < gh; ++r) {
        for (std::uint32_t c = 0; c < gw; ++c) {
            const float* p = z.data() + (std::size_t{r} * gw + c) * 3 * pp;
            for (std::uint32_t ch = 0; ch < 3; ++ch) {
                for (std::uint32_t py = 0; py < patch; ++py) {
                    for (std::uint32_t px = 0; px < patch; ++px) {
                        // (z + 1) / 2 in bf16: the add rounds, the halving
                        // is exact.
                        const float v =
                            bf16(bf16(p[ch * pp + py * patch + px]) + 1.0f) *
                            0.5f;
                        const float s = std::nearbyint(v * 255.0f);
                        const std::size_t y = std::size_t{r} * patch + py;
                        const std::size_t xx = std::size_t{c} * patch + px;
                        rgb[(y * w + xx) * 3 + ch] = static_cast<std::uint8_t>(
                            std::clamp(s, 0.0f, 255.0f));
                    }
                }
            }
        }
    }
    return rgb;
}

std::vector<std::uint8_t> hidream_generate(
    const HiDreamO1& hd, const model::TransformerModel& m,
    std::span<const tok::TokenId> prompt,
    std::span<const tok::TokenId> uncond, const HiDreamParams& p,
    const std::function<void(std::uint32_t, std::uint32_t)>& on_step,
    const std::function<bool()>& alive) {
    const std::uint32_t ps = hd.patch();
    if (p.width == 0 || p.height == 0 || p.width % ps != 0 ||
        p.height % ps != 0) {
        throw std::invalid_argument(
            "hidream: width and height must be multiples of the patch");
    }
    const bool cfg = p.guidance > 1.0f;
    if (cfg && uncond.empty()) {
        throw std::invalid_argument("hidream: guidance needs an uncond");
    }
    const std::uint32_t gh = p.height / ps, gw = p.width / ps;
    const std::size_t nz = std::size_t{gh} * gw * hd.patch_dim();

    // The start noise, in the reference's (B C H W) order, then as
    // patches (C p1 p2 inside), rounded to BF16.
    const std::vector<float> noise =
        PixArtPipeline::normal_latent(p.seed, nz);
    std::vector<float> z(nz);
    const std::uint32_t pp = ps * ps;
    for (std::uint32_t ch = 0; ch < 3; ++ch) {
        for (std::uint32_t y = 0; y < p.height; ++y) {
            for (std::uint32_t x = 0; x < p.width; ++x) {
                const float v =
                    noise[(std::size_t{ch} * p.height + y) * p.width + x];
                const std::size_t patch = std::size_t{y / ps} * gw + x / ps;
                z[patch * 3 * pp + ch * pp + (y % ps) * ps + x % ps] =
                    bf16(p.noise_scale * v);
            }
        }
    }

    // Blocks for the two sequences: each holds its prompt, then the
    // step's timestep token and patches (the default pool's 4096 tokens
    // are too few from 2048 x 2048 up: 4096 patches).
    const std::size_t n_step = 1 + std::size_t{gh} * gw;
    const std::size_t bt = m.make_cache(1).geometry().block_tokens;
    auto blocks = [&](std::size_t len) {
        return (len + n_step + bt - 1) / bt;
    };
    const std::size_t n_blocks =
        blocks(prompt.size()) + (cfg ? blocks(uncond.size()) : 0);
    auto cache = m.make_cache(static_cast<std::uint32_t>(n_blocks));
    auto ws = m.make_workspace();
    kv::PagedKvCache::Seq sc, su;
    hd.prefill(m, prompt, cache, sc, ws);
    if (cfg) hd.prefill(m, uncond, cache, su, ws);

    HiDreamUniPC sched(p.steps, p.shift);
    std::vector<float> xc(nz), xu(nz), v(nz);
    const auto total = static_cast<std::uint32_t>(sched.timesteps().size());
    for (std::uint32_t s = 0; s < total; ++s) {
        if (alive && !alive()) {
            cache.release(sc);
            if (cfg) cache.release(su);
            return {};
        }
        const float tf = static_cast<float>(sched.timesteps()[s]) / 1000.0f;
        const float t = 1.0f - tf;
        const float sigma = std::max(tf, 0.001f);
        hd.predict(m, cache, sc, ws, static_cast<std::uint32_t>(prompt.size()),
                   gh, gw, z, t, xc);
        if (cfg) {
            hd.predict(m, cache, su, ws,
                       static_cast<std::uint32_t>(uncond.size()), gh, gw, z,
                       t, xu);
        }
        for (std::size_t i = 0; i < nz; ++i) {
            const float vc = (xc[i] - z[i]) / sigma;
            float g = vc;
            if (cfg) {
                const float vu = (xu[i] - z[i]) / sigma;
                g = vu + p.guidance * (vc - vu);
            }
            v[i] = -g;
        }
        sched.step(v, z);
        for (float& e : z) e = bf16(e);
        if (on_step) on_step(s + 1, total);
    }
    cache.release(sc);
    if (cfg) cache.release(su);
    return hidream_to_rgb(z, gh, gw, ps);
}

}  // namespace locus::image
