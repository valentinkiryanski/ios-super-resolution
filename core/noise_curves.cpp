#include "noise_curves.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace hhsr {

namespace {

constexpr int kNoiseLevels = 1000;
constexpr int kNoisePatches = 100000; // Python fast_monte_carlo.py n_patches = 1e5
constexpr float kTol = 3.f;

static float get_non_linearity_xmin(float alpha, float beta) {
    const float tol_sq = kTol * kTol;
    return 0.5f * tol_sq * (alpha + std::sqrt(tol_sq * alpha * alpha + 4.f * beta));
}

static float get_non_linearity_xmax(float alpha, float beta) {
    const float tol_sq = kTol * kTol;
    float inner = (2.f + tol_sq * alpha) * (2.f + tol_sq * alpha) - 4.f * (1.f + tol_sq * beta);
    inner = std::max(0.f, inner);
    return 0.5f * (2.f + tol_sq * alpha - std::sqrt(inner));
}

static void unitary_mc(float alpha, float beta, float b, float& diff_out, float& std_out) {
    std::random_device rd;
    std::mt19937 rng(rd());
    std::normal_distribution<float> norm(0.f, 1.f);
    constexpr int patch_size = 9;

    double std_sum = 0.0;
    double diff_sum = 0.0;
    const float sigma = std::sqrt(std::max(0.f, b * alpha + beta));
    for (int p = 0; p < kNoisePatches; ++p) {
        float mean1 = 0.f, mean2 = 0.f;
        float var1 = 0.f, var2 = 0.f;
        for (int i = 0; i < patch_size; ++i) {
            float v1 = clampf(b + sigma * norm(rng), 0.f, 1.f);
            float v2 = clampf(b + sigma * norm(rng), 0.f, 1.f);
            mean1 += v1;
            mean2 += v2;
            var1 += v1 * v1;
            var2 += v2 * v2;
        }
        mean1 /= patch_size;
        mean2 /= patch_size;
        var1 = var1 / patch_size - mean1 * mean1;
        var2 = var2 / patch_size - mean2 * mean2;
        std_sum += 0.5 * (std::sqrt(std::max(0.f, var1)) + std::sqrt(std::max(0.f, var2)));
        diff_sum += std::fabs(mean1 - mean2);
    }
    std_out = (float)(std_sum / kNoisePatches);
    diff_out = (float)(diff_sum / kNoisePatches);
}

static void regular_mc(float alpha, float beta, std::vector<float>& sigmas, std::vector<float>& diffs) {
    const int n = kNoiseLevels + 1;
    for (int i = 0; i < n; ++i) {
        const float b = (float)i / (float)kNoiseLevels;
        unitary_mc(alpha, beta, b, diffs[(size_t)i], sigmas[(size_t)i]);
    }
}

static void interp_mc(const std::vector<float>& brightness,
                      float sigma_min, float sigma_max,
                      float diff_min, float diff_max,
                      std::vector<float>& sigmas, std::vector<float>& diffs,
                      int imin, int imax) {
    const float b0 = brightness[(size_t)imin - 1];
    const float b1 = brightness[(size_t)imax + 1];
    const float denom = b1 - b0;
    if (denom <= 0.f) return;

    const float sigma_min_sq = sigma_min * sigma_min;
    const float sigma_max_sq = sigma_max * sigma_max;
    const float diff_min_sq = diff_min * diff_min;
    const float diff_max_sq = diff_max * diff_max;
    for (int i = imin; i <= imax; ++i) {
        float norm_b = (brightness[(size_t)i] - b0) / denom;
        float sig_sq = norm_b * (sigma_max_sq - sigma_min_sq) + sigma_min_sq;
        float dif_sq = norm_b * (diff_max_sq - diff_min_sq) + diff_min_sq;
        sigmas[(size_t)i] = std::sqrt(std::max(0.f, sig_sq));
        diffs[(size_t)i] = std::sqrt(std::max(0.f, dif_sq));
    }
}

} // namespace

void build_noise_curves(Config& cfg) {
    static float cached_alpha = -1.f;
    static float cached_beta = -1.f;
    if (cfg.noise_curves_ready &&
        cfg.noise_std_curve.size() == (size_t)kNoiseLevels + 1 &&
        cfg.noise_diff_curve.size() == (size_t)kNoiseLevels + 1 &&
        cfg.alpha == cached_alpha && cfg.beta == cached_beta) {
        return;
    }

    const int n = kNoiseLevels + 1;
    std::vector<float> sigmas(n), diffs(n), brightness(n);
    for (int i = 0; i < n; ++i) brightness[(size_t)i] = (float)i / (float)kNoiseLevels;

    const float xmin = get_non_linearity_xmin(cfg.alpha, cfg.beta);
    const float xmax = get_non_linearity_xmax(cfg.alpha, cfg.beta);
    int imin = (int)std::ceil(xmin * kNoiseLevels) + 1;
    int imax = (int)std::floor(xmax * kNoiseLevels) - 1;

    if (imin > kNoiseLevels) {
        regular_mc(cfg.alpha, cfg.beta, sigmas, diffs);
    } else {
        imin = std::clamp(imin, 1, kNoiseLevels - 1);
        imax = std::clamp(imax, imin, kNoiseLevels - 1);
        for (int i = 0; i <= imin; ++i) {
            const float b = brightness[(size_t)i];
            unitary_mc(cfg.alpha, cfg.beta, b, diffs[(size_t)i], sigmas[(size_t)i]);
        }
        for (int i = imax; i < n; ++i) {
            const float b = brightness[(size_t)i];
            unitary_mc(cfg.alpha, cfg.beta, b, diffs[(size_t)i], sigmas[(size_t)i]);
        }
        interp_mc(brightness, sigmas[(size_t)imin], sigmas[(size_t)imax],
                  diffs[(size_t)imin], diffs[(size_t)imax], sigmas, diffs, imin, imax);
    }

    cfg.noise_std_curve.assign(sigmas.begin(), sigmas.end());
    cfg.noise_diff_curve.assign(diffs.begin(), diffs.end());
    cfg.noise_curves_ready = true;
    cached_alpha = cfg.alpha;
    cached_beta = cfg.beta;
}

} // namespace hhsr
