#include "stages.h"
#include "parallel.h"

namespace hhsr {

Image compute_grey_decimate(const Image& raw, bool bayer_mode) {
    if (!bayer_mode) return raw;
    int gh = raw.h / 2, gw = raw.w / 2;
    Image grey(gh, gw, 1);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 s = raw.at(2 * y, 2 * x) + raw.at(2 * y, 2 * x + 1) +
                    raw.at(2 * y + 1, 2 * x) + raw.at(2 * y + 1, 2 * x + 1);
            grey.at(y, x) = 0.25f * s;
        }
    }
    return grey;
}

// 5-tap binomial kernel (1 4 6 4 1)/16, applied separably. Matches the
// Gaussian pyramid downsampling used by the reference (cuda_downsample).
static Image downsample_by(const Image& src, int factor) {
    if (factor <= 1) return src;
    // Blur then subsample. Use repeated binomial blur proportional to factor.
    Image blurred = gaussian_blur(src, 0.5f * factor);
    int dh = src.h / factor, dw = src.w / factor;
    Image out(dh, dw, 1);
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
            out.at(y, x) = blurred.at(y * factor, x * factor);
    return out;
}

Pyramid build_pyramid(const Image& grey, const std::vector<int>& factors) {
    Pyramid pyr;
    // factors are defined fine-to-coarse (e.g. {1,2,4,4}); build absolute
    // downsample factors and the images at each level.
    Image cur = grey;
    int abs_factor = 1;
    for (size_t i = 0; i < factors.size(); ++i) {
        int f = factors[i];
        cur = (f == 1 && i == 0) ? grey : downsample_by(cur, f);
        abs_factor *= f;
        pyr.levels.push_back(cur);
        pyr.abs_factors.push_back(abs_factor);
    }
    return pyr;
}

Image compute_gradients(const Image& grey) {
    // Matches kernels.py: separable [-0.5,0.5] pair producing a 2-channel
    // gradient (gx, gy), reducing the image by 1 pixel in each direction.
    int gh = grey.h - 1, gw = grey.w - 1;
    if (gh < 1 || gw < 1) return Image(0, 0, 2);
    Image grad(gh, gw, 2);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 tl = grey.at(y, x),     tr = grey.at(y, x + 1);
            f32 bl = grey.at(y + 1, x), br = grey.at(y + 1, x + 1);
            // gx = horizontal diff averaged over rows; gy = vertical diff.
            grad.at(y, x, 0) = 0.5f * ((tr - tl) + (br - bl));
            grad.at(y, x, 1) = 0.5f * ((bl - tl) + (br - tr));
        }
    }
    return grad;
}

Image gaussian_blur(const Image& src, float sigma) {
    if (sigma <= 0.f) return src;
    int radius = std::max(1, (int)std::ceil(3.f * sigma));
    std::vector<f32> k(2 * radius + 1);
    f32 sum = 0.f;
    for (int i = -radius; i <= radius; ++i) {
        f32 v = std::exp(-0.5f * (i * i) / (sigma * sigma));
        k[i + radius] = v; sum += v;
    }
    for (auto& v : k) v /= sum;

    Image tmp(src.h, src.w, src.c);
    // Horizontal pass (clamp-to-edge borders).
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            for (int ch = 0; ch < src.c; ++ch) {
                f32 acc = 0.f;
                for (int i = -radius; i <= radius; ++i) {
                    int xx = clampf((f32)(x + i), 0.f, (f32)(src.w - 1));
                    acc += k[i + radius] * src.at(y, xx, ch);
                }
                tmp.at(y, x, ch) = acc;
            }
        }
    }
    Image out(src.h, src.w, src.c);
    // Vertical pass.
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            for (int ch = 0; ch < src.c; ++ch) {
                f32 acc = 0.f;
                for (int i = -radius; i <= radius; ++i) {
                    int yy = clampf((f32)(y + i), 0.f, (f32)(src.h - 1));
                    acc += k[i + radius] * tmp.at(yy, x, ch);
                }
                out.at(y, x, ch) = acc;
            }
        }
    }
    return out;
}

// Circular pad (right/bottom only) so grey dimensions are tile-aligned.
Image pad_grey_circular(const Image& grey, int tile_size) {
    int pad_h = (tile_size - grey.h % tile_size) % tile_size;
    int pad_w = (tile_size - grey.w % tile_size) % tile_size;
    if (pad_h == 0 && pad_w == 0) return grey;
    Image out(grey.h + pad_h, grey.w + pad_w, 1);
    for (int y = 0; y < out.h; ++y) {
        for (int x = 0; x < out.w; ++x) {
            int sy = y % grey.h, sx = x % grey.w;
            out.at(y, x) = grey.at(sy, sx);
        }
    }
    return out;
}

// Sobel gradients with same-size output (padding='same'), matching ICA.py.
void compute_gradients_sobel_same(const Image& grey, Image& gradx, Image& grady) {
    gradx = Image(grey.h, grey.w, 1);
    grady = Image(grey.h, grey.w, 1);
    auto sample = [&](int y, int x) {
        y = (int)clampf((f32)y, 0.f, (f32)(grey.h - 1));
        x = (int)clampf((f32)x, 0.f, (f32)(grey.w - 1));
        return grey.at(y, x);
    };
    for (int y = 0; y < grey.h; ++y) {
        for (int x = 0; x < grey.w; ++x) {
            gradx.at(y, x) =
                -sample(y, x - 1) + sample(y, x + 1);
            grady.at(y, x) =
                -sample(y - 1, x) + sample(y + 1, x);
        }
    }
}

// Per-tile 2x2 Hessian of stacked gradients (Alg. 3 precompute).
TileHessian compute_tile_hessian(const Image& gradx, const Image& grady, int tile_size,
                                 int num_threads) {
    int ny = gradx.h / tile_size;
    int nx = gradx.w / tile_size;
    TileHessian hess(ny, nx);
    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 h00 = 0, h01 = 0, h11 = 0;
            int oy = ty * tile_size, ox = tx * tile_size;
            for (int i = 0; i < tile_size; ++i) {
                for (int j = 0; j < tile_size; ++j) {
                    f32 gx = gradx.at(oy + i, ox + j);
                    f32 gy = grady.at(oy + i, ox + j);
                    h00 += gx * gx;
                    h01 += gx * gy;
                    h11 += gy * gy;
                }
            }
            hess.v00(ty, tx) = h00;
            hess.v01(ty, tx) = h01;
            hess.v11(ty, tx) = h11;
        }
    });
    return hess;
}

} // namespace hhsr
