#include "locus/image/ideogram46_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace locus::image {

double Ideogram46Sampler::ndtri(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    // Acklam's rational approximation (relative error 1.15e-9), then
    // Halley steps on Phi(x) - p = erfc(-x / sqrt 2) / 2 - p, which
    // bring it to double accuracy.
    static constexpr double a[] = {-3.969683028665376e+01,
                                   2.209460984245205e+02,
                                   -2.759285104469687e+02,
                                   1.383577518672690e+02,
                                   -3.066479806614716e+01,
                                   2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01,
                                   1.615858368580409e+02,
                                   -1.556989798598866e+02,
                                   6.680131188771972e+01,
                                   -1.328068155288572e+01};
    static constexpr double c[] = {-7.784894002430293e-03,
                                   -3.223964580411365e-01,
                                   -2.400758277161838e+00,
                                   -2.549732539343734e+00,
                                   4.374664141464968e+00,
                                   2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03,
                                   3.224671290700398e-01,
                                   2.445134137142996e+00,
                                   3.754408661907416e+00};
    constexpr double lo = 0.02425, hi = 1.0 - lo;
    double x;
    if (p < lo) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
             c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= hi) {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r +
             a[5]) *
            q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r +
             1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log1p(-p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
              c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    constexpr double kSqrt2 = 1.41421356237309504880;
    constexpr double kSqrt2Pi = 2.50662827463100050242;
    for (int it = 0; it < 2; ++it) {
        const double e = 0.5 * std::erfc(-x / kSqrt2) - p;
        const double u = e * kSqrt2Pi * std::exp(0.5 * x * x);
        x -= u / (1.0 + 0.5 * x * u);
    }
    return x;
}

std::vector<float> Ideogram46Sampler::linspace01(std::uint32_t n) {
    std::vector<float> out(n);
    if (n == 0) return out;
    if (n == 1) {
        out[0] = 0.0f;
        return out;
    }
    // aten's CPU linspace kernel: the step in the output type, the first
    // half from the start and the rest from the end.
    const float step = (1.0f - 0.0f) / static_cast<float>(n - 1);
    const std::uint32_t half = n / 2;
    for (std::uint32_t i = 0; i < n; ++i) {
        out[i] = i < half ? 0.0f + step * static_cast<float>(i)
                          : 1.0f - step * static_cast<float>(n - i - 1);
    }
    return out;
}

Ideogram46Sampler Ideogram46Sampler::load(const gguf::GgufFile& g) {
    Ideogram46Sampler s;
    const std::string p = "ideogram46.sampler.";
    if (const auto v = g.get_uint(p + "steps")) {
        s.steps = static_cast<std::uint32_t>(*v);
    }
    if (const auto v = g.get_uint(p + "known_side")) {
        s.known_side = static_cast<std::uint32_t>(*v);
    }
    const auto f = [&](const char* k, double& out) {
        const gguf::Value* v = g.find(p + k);
        if (v == nullptr) return;
        if (v->type != gguf::ValueType::kFloat64 &&
            v->type != gguf::ValueType::kFloat32) {
            throw gguf::Error("ideogram46: " + p + k + " is not a float");
        }
        out = v->f;
    };
    f("mu", s.mu);
    f("std", s.std_dev);
    f("alpha", s.alpha);
    f("logsnr_min", s.logsnr_min);
    f("logsnr_max", s.logsnr_max);
    if (s.steps == 0 || s.steps > 1000 || s.known_side == 0 ||
        !(s.std_dev > 0.0) || !(s.logsnr_min < s.logsnr_max)) {
        throw gguf::Error("ideogram46: bad sampler keys");
    }
    return s;
}

std::vector<float> Ideogram46Sampler::times(std::uint32_t n,
                                            std::uint32_t height,
                                            std::uint32_t width) const {
    if (height == 0 || width == 0) {
        throw std::invalid_argument("ideogram46: sampler needs a size");
    }
    if (n == 0) n = steps;
    // get_schedule_for_resolution, in Python floats.
    const double px = static_cast<double>(height) * width;
    const double known = static_cast<double>(known_side) * known_side;
    const double mean = mu + alpha * std::log(px / known);
    const double t_min = 1.0 / (1.0 + std::exp(0.5 * logsnr_max));
    const double t_max = 1.0 / (1.0 + std::exp(0.5 * logsnr_min));
    const auto u = linspace01(n + 1);
    std::vector<float> out(n + 1);
    for (std::uint32_t k = 0; k <= n; ++k) {
        const double z = ndtri(static_cast<double>(u[k]));
        const double y = mean + std_dev * z;
        // expit(y) = 1 / (1 + exp(-y)); at +-inf it is 1 or 0.
        const double e = 1.0 / (1.0 + std::exp(-y));
        out[k] = static_cast<float>(std::clamp(1.0 - e, t_min, t_max));
    }
    return out;
}

}  // namespace locus::image
