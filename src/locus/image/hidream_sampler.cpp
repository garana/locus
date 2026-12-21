#include "locus/image/hidream_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "locus/image/pixart_pipeline.hpp"
#include "locus/image/qwen_edit_image.hpp"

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

namespace {

/** The start noise, in the reference's (B C H W) order, then as patches
 *  (C p1 p2 inside), rounded to BF16. */
std::vector<float> start_patches(const HiDreamO1& hd, const HiDreamParams& p) {
    const std::uint32_t ps = hd.patch();
    const std::uint32_t gw = p.width / ps;
    const std::size_t nz =
        std::size_t{p.height / ps} * gw * hd.patch_dim();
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
    return z;
}

/** The KV blocks for one sequence: its prompt, then a step's rows. */
std::size_t seq_blocks(const model::TransformerModel& m, std::size_t prompt,
                       std::size_t step) {
    const std::size_t bt = m.make_cache(1).geometry().block_tokens;
    return (prompt + step + bt - 1) / bt;
}

/**
 * The UniPC loop of generate_image: predict(cond, z, t, x0) for the
 * conditional (cond true) and the unconditional prediction, CFG, the
 * scheduler step and the BF16 rounding of z.
 *
 * @returns false when alive() stopped it.
 */
bool unipc_loop(
    const HiDreamParams& p, bool cfg, std::vector<float>& z,
    const std::function<void(bool, std::span<const float>, float,
                             std::span<float>)>& predict,
    const std::function<void(std::uint32_t, std::uint32_t)>& on_step,
    const std::function<bool()>& alive) {
    const std::size_t nz = z.size();
    HiDreamUniPC sched(p.steps, p.shift);
    std::vector<float> xc(nz), xu(nz), v(nz);
    const auto total = static_cast<std::uint32_t>(sched.timesteps().size());
    for (std::uint32_t s = 0; s < total; ++s) {
        if (alive && !alive()) return false;
        const float tf = static_cast<float>(sched.timesteps()[s]) / 1000.0f;
        const float t = 1.0f - tf;
        const float sigma = std::max(tf, 0.001f);
        predict(true, z, t, xc);
        if (cfg) predict(false, z, t, xu);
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
    return true;
}

void check_size(const HiDreamO1& hd, std::uint32_t w, std::uint32_t h) {
    const std::uint32_t ps = hd.patch();
    if (w == 0 || h == 0 || w % ps != 0 || h % ps != 0) {
        throw std::invalid_argument(
            "hidream: width and height must be multiples of the patch");
    }
}

/** Python's round() on a double: half to even. */
std::int64_t py_round(double x) {
    return static_cast<std::int64_t>(std::nearbyint(x));
}

}  // namespace

std::vector<std::uint8_t> hidream_generate(
    const HiDreamO1& hd, const model::TransformerModel& m,
    std::span<const tok::TokenId> prompt,
    std::span<const tok::TokenId> uncond, const HiDreamParams& p,
    const std::function<void(std::uint32_t, std::uint32_t)>& on_step,
    const std::function<bool()>& alive) {
    check_size(hd, p.width, p.height);
    const bool cfg = p.guidance > 1.0f;
    if (cfg && uncond.empty()) {
        throw std::invalid_argument("hidream: guidance needs an uncond");
    }
    const std::uint32_t ps = hd.patch();
    const std::uint32_t gh = p.height / ps, gw = p.width / ps;
    std::vector<float> z = start_patches(hd, p);

    // Blocks for the two sequences: each holds its prompt, then the
    // step's timestep token and patches (the default pool's 4096 tokens
    // are too few from 2048 x 2048 up: 4096 patches).
    const std::size_t n_step = 1 + std::size_t{gh} * gw;
    const std::size_t n_blocks =
        seq_blocks(m, prompt.size(), n_step) +
        (cfg ? seq_blocks(m, uncond.size(), n_step) : 0);
    auto cache = m.make_cache(static_cast<std::uint32_t>(n_blocks));
    auto ws = m.make_workspace();
    kv::PagedKvCache::Seq sc, su;
    hd.prefill(m, prompt, cache, sc, ws);
    if (cfg) hd.prefill(m, uncond, cache, su, ws);

    const bool done = unipc_loop(
        p, cfg, z,
        [&](bool cond, std::span<const float> zz, float t,
            std::span<float> x0) {
            const auto& ids = cond ? prompt : uncond;
            hd.predict(m, cache, cond ? sc : su, ws,
                       static_cast<std::uint32_t>(ids.size()), gh, gw, zz, t,
                       x0);
        },
        on_step, alive);
    cache.release(sc);
    if (cfg) cache.release(su);
    if (!done) return {};
    return hidream_to_rgb(z, gh, gw, ps);
}

Rgb8 hidream_resize_ref(const Rgb8& in, std::uint32_t side,
                        std::uint32_t patch) {
    if (in.w == 0 || in.h == 0 || side == 0 || patch == 0) {
        throw std::invalid_argument("hidream: empty reference image");
    }
    // The reference runs under Pillow 13 (the hidream lock, i#1540), so
    // every resize here takes Pillow 13's pass order (i#1553).
    Rgb8 img = in;
    while (std::min(img.w, img.h) >= 2 * side) {
        img = resize_box(img, img.w / 2, img.h / 2, Pillow::v13);
    }
    const double w = img.w, h = img.h;
    const std::int64_t s_max = std::int64_t{side} * side, m = patch;
    const double scale = std::sqrt(static_cast<double>(s_max) / (w * h));
    const auto down = [&](std::int64_t v) { return v / m * m; };
    const std::int64_t rw = down(py_round(w * scale)),
                       fw = down(static_cast<std::int64_t>(
                           std::floor(w * scale))),
                       rh = down(py_round(h * scale)),
                       fh = down(static_cast<std::int64_t>(
                           std::floor(h * scale)));
    std::pair<std::int64_t, std::int64_t> sizes[4] = {
        {rw, rh}, {rw, fh}, {fw, rh}, {fw, fh}};
    // sorted(..., key=area, reverse=True) is stable.
    std::stable_sort(std::begin(sizes), std::end(sizes),
                     [](const auto& a, const auto& b) {
                         return a.first * a.second > b.first * b.second;
                     });
    auto size = sizes[3];  // the loop's last when none fits
    for (const auto& s : sizes) {
        if (s.first * s.second <= s_max) {
            size = s;
            break;
        }
    }
    const auto [nw, nh] = size;
    if (nw <= 0 || nh <= 0) {
        throw std::invalid_argument(
            "hidream: a reference image too thin for one patch");
    }
    const double s1 = w / static_cast<double>(nw);
    const double s2 = h / static_cast<double>(nh);
    Rgb8 out{static_cast<std::uint32_t>(nw), static_cast<std::uint32_t>(nh),
             {}};
    out.rgb.resize(static_cast<std::size_t>(nw) * nh * 3);
    if (s1 < s2) {
        const auto th = static_cast<std::uint32_t>(py_round(h / s1));
        const Rgb8 r = resize_bicubic(img, out.w, th, Pillow::v13);
        const std::uint32_t top = (th - out.h) / 2;
        std::copy_n(r.rgb.begin() + std::size_t{top} * r.w * 3,
                    out.rgb.size(), out.rgb.begin());
    } else {
        const auto tw = static_cast<std::uint32_t>(py_round(w / s2));
        const Rgb8 r = resize_bicubic(img, tw, out.h, Pillow::v13);
        const std::uint32_t left = (tw - out.w) / 2;
        for (std::uint32_t y = 0; y < out.h; ++y) {
            std::copy_n(r.rgb.begin() + (std::size_t{y} * r.w + left) * 3,
                        std::size_t{out.w} * 3,
                        out.rgb.begin() + std::size_t{y} * out.w * 3);
        }
    }
    return out;
}

std::pair<std::uint32_t, std::uint32_t> hidream_cond_size(std::uint32_t side,
                                                          double ratio) {
    const double s = static_cast<double>(side);
    const double width = std::sqrt(s * s * ratio);
    const double height = width / ratio;
    return {static_cast<std::uint32_t>(width / 32) * 32,
            static_cast<std::uint32_t>(height / 32) * 32};
}

std::vector<std::uint8_t> hidream_edit(
    const HiDreamO1& hd, const model::TransformerModel& m,
    const Qwen3Vision& vision, const tok::Tokenizer& tok,
    std::string_view instruction, std::span<const Rgb8> refs,
    const HiDreamEditParams& ep, std::uint32_t& out_w, std::uint32_t& out_h,
    const std::function<void(std::uint32_t, std::uint32_t)>& on_step,
    const std::function<bool()>& alive) {
    const auto k = static_cast<std::uint32_t>(refs.size());
    if (k == 0) {
        throw std::invalid_argument("hidream: an edit needs an image");
    }
    const std::uint32_t ps = hd.patch();
    HiDreamParams p = ep.base;
    // keep_original_aspect: the one reference, resized at aspect_side,
    // sets the target's size and is not resized again.
    const bool keep = ep.keep_aspect && k == 1;
    Rgb8 kept;
    if (keep) {
        kept = hidream_resize_ref(refs[0], ep.aspect_side, ps);
        p.width = kept.w;
        p.height = kept.h;
    }
    check_size(hd, p.width, p.height);
    const bool cfg = p.guidance > 1.0f;
    const std::uint32_t gh = p.height / ps, gw = p.width / ps;
    const std::uint32_t side = std::max(p.width, p.height);
    const std::uint32_t max_size = k == 1   ? side
                                   : k == 2 ? side * 48 / 64
                                   : k <= 4 ? side / 2
                                   : k <= 8 ? side * 24 / 64
                                            : side / 4;
    const std::uint32_t cond_side = k <= 4 ? 384 : k <= 8 ? 288 : 192;

    // Each reference: its patches (x / 255, then (x - 0.5) / 0.5, as
    // TENSOR_TRANSFORM; row-major, C p1 p2 inside) and, from the
    // condition copy, the vision tower's tokens and deepstack features.
    const std::uint32_t pd = hd.patch_dim(), pp = ps * ps;
    std::vector<HiDreamO1::Grid> ref_grids, cond_grids;
    std::vector<float> ref_patches;
    std::vector<Qwen3Vision::Encoded> enc;
    const backend::Ops op = m.ops();
    for (std::uint32_t i = 0; i < k; ++i) {
        const Rgb8 r = keep ? kept : hidream_resize_ref(refs[i], max_size, ps);
        const std::uint32_t rh = r.h / ps, rw = r.w / ps;
        ref_grids.push_back({rh, rw});
        const std::size_t at = ref_patches.size();
        ref_patches.resize(at + std::size_t{rh} * rw * pd);
        for (std::uint32_t y = 0; y < r.h; ++y) {
            for (std::uint32_t x = 0; x < r.w; ++x) {
                const std::size_t patch = std::size_t{y / ps} * rw + x / ps;
                for (std::uint32_t c = 0; c < 3; ++c) {
                    const float v = static_cast<float>(
                                        r.rgb[(std::size_t{y} * r.w + x) * 3 +
                                              c]) /
                                    255.0f;
                    ref_patches[at + patch * pd + c * pp + (y % ps) * ps +
                                x % ps] = (v - 0.5f) / 0.5f;
                }
            }
        }
        const auto [cw, ch] = hidream_cond_size(
            cond_side, static_cast<double>(r.w) / static_cast<double>(r.h));
        // The processor's smart_resize keeps a size that is already a
        // multiple of 32 inside its pixel bounds.
        if (qwen_smart_resize(ch, cw, 32, 65536, 16777216) !=
            std::pair<std::uint32_t, std::uint32_t>{ch, cw}) {
            throw std::invalid_argument(
                "hidream: a reference image's aspect is too extreme");
        }
        const Rgb8 c = resize_lanczos(r, cw, ch, Pillow::v13);
        const std::uint32_t unit = vision.patch_size();
        enc.push_back(vision.encode(vision.patches(c.rgb, ch, cw), ch / unit,
                                    cw / unit, op));
        cond_grids.push_back({ch / unit / vision.merge_size(),
                              cw / unit / vision.merge_size()});
    }
    // The tokens image by image; each deepstack layer likewise.
    std::vector<float> embeds, deepstack;
    const std::size_t layers = enc.front().deepstack.size();
    for (const auto& e : enc) embeds.insert(embeds.end(), e.embeds.begin(),
                                            e.embeds.end());
    for (std::size_t l = 0; l < layers; ++l) {
        for (const auto& e : enc) {
            deepstack.insert(deepstack.end(), e.deepstack[l].begin(),
                             e.deepstack[l].end());
        }
    }

    const auto cond = hd.edit_prompt(tok, instruction, cond_grids);
    HiDreamO1::EditPrompt uncond;
    if (cfg) uncond = hd.edit_prompt(tok, " ", cond_grids);
    std::size_t n_ref = 0;
    for (const auto& g : ref_grids) n_ref += std::size_t{g.h} * g.w;
    const std::size_t n_step = 1 + std::size_t{gh} * gw + n_ref;
    const std::size_t n_blocks =
        seq_blocks(m, cond.ids.size(), n_step) +
        (cfg ? seq_blocks(m, uncond.ids.size(), n_step) : 0);
    auto cache = m.make_cache(static_cast<std::uint32_t>(n_blocks));
    auto ws = m.make_workspace();
    kv::PagedKvCache::Seq sc, su;
    hd.prefill_edit(m, cond, embeds, deepstack, cache, sc, ws);
    if (cfg) hd.prefill_edit(m, uncond, embeds, deepstack, cache, su, ws);

    std::vector<float> z = start_patches(hd, p);
    const bool done = unipc_loop(
        p, cfg, z,
        [&](bool c, std::span<const float> zz, float t, std::span<float> x0) {
            hd.predict_edit(m, cache, c ? sc : su, ws, c ? cond : uncond, gh,
                            gw, ref_grids, zz, ref_patches, t, x0);
        },
        on_step, alive);
    cache.release(sc);
    if (cfg) cache.release(su);
    if (!done) return {};
    out_w = p.width;
    out_h = p.height;
    return hidream_to_rgb(z, gh, gw, ps);
}

}  // namespace locus::image
