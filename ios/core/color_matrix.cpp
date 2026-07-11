#include "stages.h"

namespace hhsr {

// Apply color matrix transformation (XYZ to RGB or camera to sRGB)
Image apply_color_matrix(const Image& img, const float matrix[9]) {
    Image out(img.h, img.w, img.c);
    
    for (int y = 0; y < img.h; ++y) {
        for (int x = 0; x < img.w; ++x) {
            for (int ch = 0; ch < img.c; ++ch) {
                float sum = 0.f;
                for (int i = 0; i < 3; ++i) {
                    sum += img.at(y, x, i) * matrix[ch * 3 + i];
                }
                out.at(y, x, ch) = sum;
            }
        }
    }
    return out;
}

} // namespace hhsr
