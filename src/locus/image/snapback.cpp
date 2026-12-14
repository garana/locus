// Ideogram 4.6's diff_snapback (i#1552), with OpenCV's GaussianBlur,
// distanceTransform (DIST_L2, mask 5), dilate with an elliptic element
// and the float RGB <-> Lab conversions written out.

#include "locus/image/snapback.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace locus::image {

namespace {

/** OpenCV's BORDER_REFLECT_101 index for i in (-n, 2 n). */
int reflect101(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

/** GaussianBlur(src, (0, 0), sigma) on float32 [h][w]: OpenCV's kernel
 *  (65 taps at sigma 8: 2 round(4 sigma) + 1, rows then columns). */
std::vector<float> gaussian_blur(const std::vector<float>& src, int w, int h,
                                 double sigma) {
    const int n = (static_cast<int>(std::lround(sigma * 8 + 1))) | 1;
    std::vector<float> k(static_cast<std::size_t>(n));
    const double s2 = -0.5 / (sigma * sigma);
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        const double x = i - (n - 1) * 0.5;
        k[i] = static_cast<float>(std::exp(s2 * x * x));
        sum += k[i];
    }
    for (float& v : k) v = static_cast<float>(v * (1.0 / sum));
    const int r = n / 2;
    std::vector<float> tmp(src.size()), dst(src.size());
    for (int y = 0; y < h; ++y) {
        const float* s = src.data() + std::size_t(y) * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0;
            for (int i = 0; i < n; ++i) {
                acc += k[i] * s[reflect101(x + i - r, w)];
            }
            tmp[std::size_t(y) * w + x] = acc;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0;
            for (int i = 0; i < n; ++i) {
                const auto yy = std::size_t(reflect101(y + i - r, h));
                acc += k[i] * tmp[yy * w + x];
            }
            dst[std::size_t(y) * w + x] = acc;
        }
    }
    return dst;
}

/** distanceTransform(1 - core, DIST_L2, 5): each pixel's 5 x 5 chamfer
 *  distance (steps 1, 1.4, 2.1969 in 16.16 fixed point) to the nearest
 *  core pixel; outside the image counts as far, not as core. */
std::vector<float> chamfer5(const std::vector<std::uint8_t>& core, int w,
                            int h) {
    constexpr int kB = 2;  // border
    constexpr std::uint64_t kHv = 65536, kDiag = 91750, kLong = 143976;
    constexpr std::uint64_t kFar = std::uint64_t{1} << 40;
    const int sw = w + 2 * kB;
    std::vector<std::uint64_t> t(std::size_t(sw) * (h + 2 * kB), kFar);
    const auto at = [&](int y, int x) -> std::uint64_t& {
        return t[std::size_t(y + kB) * sw + (x + kB)];
    };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (core[std::size_t(y) * w + x] != 0) {
                at(y, x) = 0;
                continue;
            }
            std::uint64_t m = std::min({at(y - 2, x - 1) + kLong,
                                        at(y - 2, x + 1) + kLong,
                                        at(y - 1, x - 2) + kLong,
                                        at(y - 1, x - 1) + kDiag,
                                        at(y - 1, x) + kHv,
                                        at(y - 1, x + 1) + kDiag,
                                        at(y - 1, x + 2) + kLong,
                                        at(y, x - 1) + kHv});
            at(y, x) = std::min(m, kFar);
        }
    }
    std::vector<float> d(std::size_t(w) * h);
    for (int y = h - 1; y >= 0; --y) {
        for (int x = w - 1; x >= 0; --x) {
            std::uint64_t m = std::min({at(y, x),
                                        at(y + 2, x + 1) + kLong,
                                        at(y + 2, x - 1) + kLong,
                                        at(y + 1, x + 2) + kLong,
                                        at(y + 1, x + 1) + kDiag,
                                        at(y + 1, x) + kHv,
                                        at(y + 1, x - 1) + kDiag,
                                        at(y + 1, x - 2) + kLong,
                                        at(y, x + 1) + kHv});
            m = std::min(m, kFar);
            at(y, x) = m;
            d[std::size_t(y) * w + x] =
                static_cast<float>(m) * (1.0f / 65536.0f);
        }
    }
    return d;
}

/** dilate(core, ellipse(k, k)) & ~core, for odd k: OpenCV's elliptic
 *  element (row dy spans c +- round(c sqrt(1 - dy^2 / r^2))), with
 *  nothing outside the image. */
std::vector<std::uint8_t> ring(const std::vector<std::uint8_t>& core, int w,
                               int h, int k) {
    const int r = k / 2;
    std::vector<int> span(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        const double dy = i - r, r2 = double(r) * r;
        span[i] = static_cast<int>(std::lround(r * std::sqrt((r2 - dy * dy) /
                                                             r2)));
    }
    // Each pixel's horizontal distance to the nearest core pixel in its
    // row (or a large value).
    const int far = w + k + 1;
    std::vector<int> hd(std::size_t(w) * h, far);
    for (int y = 0; y < h; ++y) {
        int* row = hd.data() + std::size_t(y) * w;
        const std::uint8_t* c = core.data() + std::size_t(y) * w;
        int last = -far;
        for (int x = 0; x < w; ++x) {
            if (c[x] != 0) last = x;
            row[x] = x - last;
        }
        last = 2 * far;
        for (int x = w - 1; x >= 0; --x) {
            if (c[x] != 0) last = x;
            row[x] = std::min(row[x], last - x);
        }
    }
    std::vector<std::uint8_t> out(core.size(), 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (core[std::size_t(y) * w + x] != 0) continue;
            const int lo = std::max(0, y - r), hi = std::min(h - 1, y + r);
            for (int yy = lo; yy <= hi; ++yy) {
                if (hd[std::size_t(yy) * w + x] <= span[yy - y + r]) {
                    out[std::size_t(y) * w + x] = 1;
                    break;
                }
            }
        }
    }
    return out;
}

// OpenCV's sRGB D65 matrices and white point (color_lab.cpp).
constexpr float kXn = 0.950456f, kZn = 1.088754f;
constexpr float kToXyz[9] = {0.412453f, 0.357580f, 0.180423f,
                             0.212671f, 0.715160f, 0.072169f,
                             0.019334f, 0.119193f, 0.950227f};
constexpr float kToRgb[9] = {3.240479f, -1.53715f,  -0.498535f,
                             -0.969256f, 1.875991f, 0.041556f,
                             0.055648f,  -0.204043f, 1.057311f};

float to_linear(float v) {
    return v <= 0.04045f ? v / 12.92f
                         : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

float to_srgb(float v) {
    return v <= 0.0031308f ? 12.92f * v
                           : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

/** cvtColor(rgb / 255, COLOR_RGB2LAB) for one pixel. */
void rgb_to_lab(const std::uint8_t* p, float* lab) {
    const float r = to_linear(p[0] / 255.0f), g = to_linear(p[1] / 255.0f),
                b = to_linear(p[2] / 255.0f);
    const float x = (kToXyz[0] * r + kToXyz[1] * g + kToXyz[2] * b) / kXn;
    const float y = kToXyz[3] * r + kToXyz[4] * g + kToXyz[5] * b;
    const float z = (kToXyz[6] * r + kToXyz[7] * g + kToXyz[8] * b) / kZn;
    const auto f = [](float t) {
        return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f;
    };
    const float fx = f(x), fy = f(y), fz = f(z);
    lab[0] = y > 0.008856f ? 116.0f * fy - 16.0f : 903.3f * y;
    lab[1] = 500.0f * (fx - fy);
    lab[2] = 200.0f * (fy - fz);
}

/** cvtColor(lab, COLOR_LAB2RGB), clipped to [0, 1], times 255, rounded. */
void lab_to_rgb(const float* lab, std::uint8_t* p) {
    const float l_thr = 0.008856f * 903.3f;
    const float f_thr = 7.787f * 0.008856f + 16.0f / 116.0f;
    float y, fy;
    if (lab[0] <= l_thr) {
        y = lab[0] / 903.3f;
        fy = 7.787f * y + 16.0f / 116.0f;
    } else {
        fy = (lab[0] + 16.0f) / 116.0f;
        y = fy * fy * fy;
    }
    float fxz[2] = {lab[1] / 500.0f + fy, fy - lab[2] / 200.0f};
    for (float& v : fxz) {
        v = v <= f_thr ? (v - 16.0f / 116.0f) / 7.787f : v * v * v;
    }
    const float x = fxz[0] * kXn, z = fxz[1] * kZn;
    for (int c = 0; c < 3; ++c) {
        float v = kToRgb[3 * c] * x + kToRgb[3 * c + 1] * y +
                  kToRgb[3 * c + 2] * z;
        v = to_srgb(std::clamp(v, 0.0f, 1.0f));
        p[c] = static_cast<std::uint8_t>(
            std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    }
}

}  // namespace

Rgb8 diff_snapback(const Rgb8& output, const Rgb8& reference,
                   const SnapbackOptions& opt, std::vector<float>* alpha) {
    if (output.w == 0 || output.h == 0 || output.w != reference.w ||
        output.h != reference.h ||
        output.rgb.size() != std::size_t{output.w} * output.h * 3 ||
        reference.rgb.size() != output.rgb.size()) {
        throw std::invalid_argument("snapback: images must be the same size");
    }
    const int w = static_cast<int>(output.w), h = static_cast<int>(output.h);
    const std::size_t np = std::size_t(w) * h;
    const std::uint8_t* o = output.rgb.data();
    const std::uint8_t* rf = reference.rgb.data();

    // The mean |output - reference| per pixel, blurred, then the core.
    std::vector<float> d(np);
    for (std::size_t i = 0; i < np; ++i) {
        float s = 0;
        for (int c = 0; c < 3; ++c) {
            s += std::abs(float(o[3 * i + c]) - float(rf[3 * i + c]));
        }
        d[i] = s / 3.0f;
    }
    if (opt.blur > 0) d = gaussian_blur(d, w, h, opt.blur);
    std::vector<std::uint8_t> core(np);
    bool any = false;
    for (std::size_t i = 0; i < np; ++i) {
        core[i] = d[i] >= opt.change_thr ? 1 : 0;
        any = any || core[i] != 0;
    }

    // The blend weight: a smoothstep of the distance to the core.
    std::vector<float> a(np);
    if (opt.feather > 0) {
        const auto dist = chamfer5(core, w, h);
        for (std::size_t i = 0; i < np; ++i) {
            const float v =
                std::clamp(1.0f - dist[i] / opt.feather, 0.0f, 1.0f);
            a[i] = v * v * (3.0f - 2.0f * v);
        }
    } else {
        for (std::size_t i = 0; i < np; ++i) a[i] = core[i];
    }

    // The output's color, shifted in Lab to the reference's over the ring.
    std::vector<std::uint8_t> shaded;
    if (opt.shade_match && any) {
        const int k = 2 * std::max(static_cast<int>(std::lround(opt.feather)),
                                   1) + 1;
        const auto rg = ring(core, w, h, k);
        std::size_t n_ring = 0;
        for (auto v : rg) n_ring += v;
        if (n_ring > 50) {
            std::vector<float> lo(np * 3), lr(np * 3);
            double so[3] = {0, 0, 0}, sr[3] = {0, 0, 0};
            for (std::size_t i = 0; i < np; ++i) {
                rgb_to_lab(o + 3 * i, &lo[3 * i]);
                rgb_to_lab(rf + 3 * i, &lr[3 * i]);
                if (rg[i] == 0) continue;
                for (int c = 0; c < 3; ++c) {
                    so[c] += lo[3 * i + c];
                    sr[c] += lr[3 * i + c];
                }
            }
            float shift[3];
            for (int c = 0; c < 3; ++c) {
                shift[c] = static_cast<float>(
                    double(static_cast<float>(sr[c] / double(n_ring))) -
                    double(static_cast<float>(so[c] / double(n_ring))));
            }
            shaded.resize(np * 3);
            for (std::size_t i = 0; i < np; ++i) {
                float lab[3];
                for (int c = 0; c < 3; ++c) lab[c] = lo[3 * i + c] + shift[c];
                lab_to_rgb(lab, &shaded[3 * i]);
            }
            o = shaded.data();
        }
    }

    Rgb8 res{output.w, output.h, std::vector<std::uint8_t>(np * 3)};
    for (std::size_t i = 0; i < np; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v = float(rf[3 * i + c]) * (1.0f - a[i]) +
                            float(o[3 * i + c]) * a[i];
            res.rgb[3 * i + c] =
                static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    }
    if (alpha != nullptr) *alpha = std::move(a);
    return res;
}

}  // namespace locus::image
