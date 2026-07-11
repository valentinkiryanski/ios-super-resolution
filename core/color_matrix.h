#pragma once
#include "types.h"

namespace hhsr {

// Apply color matrix transformation (XYZ to RGB or camera to sRGB)
Image apply_color_matrix(const Image& img, const float matrix[9]);

} // namespace hhsr
