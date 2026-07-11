#pragma once
#include "types.h"

namespace hhsr {

// Simple tone mapping curve (gamma correction)
Image apply_gamma(const Image& img, float gamma);

// Apply color saturation
Image apply_saturation(const Image& img, float saturation);

// Clamp values to [0, 1] range
Image clamp_to_01(const Image& img);

} // namespace hhsr
