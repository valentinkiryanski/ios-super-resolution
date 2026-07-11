#include "stages.h"
#include <cmath>

namespace hhsr {

// Simple tone mapping curve (gamma correction)
Image apply_gamma(const Image& img, float gamma) {
    Image out(img.h, img.w, img.c);
    float inv_gamma = 1.0f / gamma;
    
    for (size_t i = 0; i < img.data.size(); ++i) {
        out.data[i] = std::pow(std::max(img.data[i], 0.f), inv_gamma);
    }
    return out;
}

// Apply color saturation
Image apply_saturation(const Image& img, float saturation) {
    if (img.c != 3) return img; // Only for RGB
    
    Image out(img.h, img.w, img.c);
    
    for (int y = 0; y < img.h; ++y) {
        for (int x = 0; x < img.w; ++x) {
            float r = img.at(y, x, 0);
            float g = img.at(y, x, 1);
            float b = img.at(y, x, 2);
            
            // Convert to luminance
            float lum = 0.299f * r + 0.587f * g + 0.114f * b;
            
            // Apply saturation
            out.at(y, x, 0) = lum + saturation * (r - lum);
            out.at(y, x, 1) = lum + saturation * (g - lum);
            out.at(y, x, 2) = lum + saturation * (b - lum);
        }
    }
    return out;
}

// Clamp values to [0, 1] range
Image clamp_to_01(const Image& img) {
    Image out(img.h, img.w, img.c);
    
    for (size_t i = 0; i < img.data.size(); ++i) {
        out.data[i] = std::max(0.f, std::min(img.data[i], 1.f));
    }
    return out;
}

} // namespace hhsr
