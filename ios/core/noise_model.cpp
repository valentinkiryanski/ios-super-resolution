#include "stages.h"
#include <cmath>

namespace hhsr {

// Monte Carlo noise model curves (precomputed for iPhone 15 Pro typical ISO)
// These values are approximated from Python's fast_monte_carlo.py with alpha=1.80710882e-4, beta=3.1937599182e-6
// For production, these should be computed per-camera using the exact ISO-specific alpha/beta

static const int NOISE_CURVE_SIZE = 1001;
static const float DEFAULT_STD_CURVE[1001] = {
    // Standard deviation curve from Monte Carlo simulation
    // This is a placeholder - actual values should be computed using fast_monte_carlo.py
    // For now, use the affine approximation as fallback
};
static const float DEFAULT_DIFF_CURVE[1001] = {
    // Difference curve from Monte Carlo simulation  
    // This is a placeholder - actual values should be computed using fast_monte_carlo.py
    // For now, use the affine approximation as fallback
};

// Initialize noise model curves in config
void init_noise_model(Config& cfg) {
    if (cfg.std_curve.empty()) {
        cfg.std_curve.resize(NOISE_CURVE_SIZE);
        cfg.diff_curve.resize(NOISE_CURVE_SIZE);
        
        // For now, use affine approximation: sigma^2 = alpha*I + beta
        // In production, replace with actual Monte Carlo curves
        for (int i = 0; i < NOISE_CURVE_SIZE; ++i) {
            float brightness = (float)i / (NOISE_CURVE_SIZE - 1);
            float sigma_sq = cfg.alpha * brightness + cfg.beta;
            float sigma = std::sqrt(std::max(sigma_sq, 1e-8f));
            cfg.std_curve[i] = sigma;
            cfg.diff_curve[i] = sigma; // Approximation: diff ~ sigma
        }
    }
}

// Interpolate noise model at given brightness
void get_noise_model(float brightness, const Config& cfg, float& sigma, float& diff) {
    if (cfg.std_curve.empty() || cfg.diff_curve.empty()) {
        // Fallback to affine model
        float sigma_sq = cfg.alpha * brightness + cfg.beta;
        sigma = std::sqrt(std::max(sigma_sq, 1e-8f));
        diff = sigma;
        return;
    }
    
    // Linear interpolation from precomputed curves
    brightness = std::max(0.f, std::min(brightness, 1.f));
    float idx = brightness * (NOISE_CURVE_SIZE - 1);
    int i0 = (int)std::floor(idx);
    int i1 = std::min(i0 + 1, NOISE_CURVE_SIZE - 1);
    float t = idx - i0;
    
    sigma = (1 - t) * cfg.std_curve[i0] + t * cfg.std_curve[i1];
    diff = (1 - t) * cfg.diff_curve[i0] + t * cfg.diff_curve[i1];
}

} // namespace hhsr
