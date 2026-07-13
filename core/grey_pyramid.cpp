#include "stages.h"
#include "fft_util.h"
#include "parallel.h"
#include <cmath>
#include <vector>
#include <algorithm>

namespace hhsr {

namespace {

// utils_image.py fft_lowpass: fft2 -> fftshift -> zero outer quarter -> ifftshift -> ifft2 -> real.
static void fft_lowpass_2d(Image& img) {
    const int h = img.h, w = img.w;
    std::vector<c64> spec((size_t)h * w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            spec[(size_t)y * w + x] = c64(img.at(y, x), 0.f);

    std::vector<c64> row((size_t)w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) row[(size_t)x] = spec[(size_t)y * w + x];
        fft1d(row, false);
        for (int x = 0; x < w; ++x) spec[(size_t)y * w + x] = row[(size_t)x];
    }
    row.assign((size_t)h, c64(0.f, 0.f));
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) row[(size_t)y] = spec[(size_t)y * w + x];
        fft1d(row, false);
        for (int y = 0; y < h; ++y) spec[(size_t)y * w + x] = row[(size_t)y];
    }

    auto fftshift2d = [&](std::vector<c64>& data) {
        for (int y = 0; y < h / 2; ++y)
            for (int x = 0; x < w / 2; ++x) {
                std::swap(data[(size_t)y * w + x], data[(size_t)(y + h / 2) * w + (x + w / 2)]);
                std::swap(data[(size_t)y * w + (x + w / 2)], data[(size_t)(y + h / 2) * w + x]);
            }
    };
    fftshift2d(spec);
    int zy = h / 4, zx = w / 4;
    for (int y = 0; y < zy; ++y)
        for (int x = 0; x < w; ++x) {
            spec[(size_t)y * w + x] = c64(0.f, 0.f);
            spec[(size_t)(h - 1 - y) * w + x] = c64(0.f, 0.f);
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < zx; ++x) {
            spec[(size_t)y * w + x] = c64(0.f, 0.f);
            spec[(size_t)y * w + (w - 1 - x)] = c64(0.f, 0.f);
        }
    fftshift2d(spec);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) row[(size_t)x] = spec[(size_t)y * w + x];
        fft1d(row, true);
        for (int x = 0; x < w; ++x) spec[(size_t)y * w + x] = row[(size_t)x];
    }
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) row[(size_t)y] = spec[(size_t)y * w + x];
        fft1d(row, true);
        for (int y = 0; y < h; ++y) spec[(size_t)y * w + x] = row[(size_t)y];
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.at(y, x) = spec[(size_t)y * w + x].real();
}

// scipy.ndimage _gaussian_kernel1d (utils_image.py cuda_downsample).
static std::vector<f32> gaussian_kernel1d(f32 sigma, int radius) {
    std::vector<f32> k(2 * radius + 1);
    f32 sum = 0.f;
    for (int i = -radius; i <= radius; ++i) {
        f32 v = std::exp(-0.5f * (i * i) / (sigma * sigma));
        k[(size_t)(i + radius)] = v;
        sum += v;
    }
    for (auto& v : k) v /= sum;
    return k;
}

static Image convolve_separable(const Image& src, const std::vector<f32>& k) {
    int radius = (int)k.size() / 2;
    Image tmp(src.h, src.w, 1), out(src.h, src.w, 1);
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            f32 acc = 0.f;
            for (int i = -radius; i <= radius; ++i) {
                int xx = (int)clampf((f32)(x + i), 0.f, (f32)(src.w - 1));
                acc += k[(size_t)(i + radius)] * src.at(y, xx);
            }
            tmp.at(y, x) = acc;
        }
    }
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            f32 acc = 0.f;
            for (int i = -radius; i <= radius; ++i) {
                int yy = (int)clampf((f32)(y + i), 0.f, (f32)(src.h - 1));
                acc += k[(size_t)(i + radius)] * tmp.at(yy, x);
            }
            out.at(y, x) = acc;
        }
    }
    return out;
}

// utils_image.py cuda_downsample with scipy Gaussian kernel.
static Image cuda_downsample(const Image& src, int factor) {
    if (factor <= 1) return src;
    f32 sigma = 0.5f * factor;
    int radius = (int)(4.f * sigma + 0.5f);
    auto k = gaussian_kernel1d(sigma, radius);
    std::vector<f32> k_rev = k;
    std::reverse(k_rev.begin(), k_rev.end());
    Image filtered = convolve_separable(src, k_rev);
    int dh = src.h / factor, dw = src.w / factor;
    Image out(dh, dw, 1);
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
            out.at(y, x) = filtered.at(y * factor, x * factor);
    return out;
}

} // namespace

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

Image compute_grey_align(const Image& raw, bool bayer_mode, int num_threads) {
    if (!bayer_mode) return raw;
    Image grey(raw.h, raw.w, 1);
    parallel_rows(raw.h, num_threads, [&](int y) {
        for (int x = 0; x < raw.w; ++x)
            grey.at(y, x) = raw.at(y, x);
    });
    fft_lowpass_2d(grey);
    return grey;
}

Pyramid build_pyramid(const Image& grey, const std::vector<int>& factors) {
    Pyramid pyr;
    Image cur = grey;
    int abs_factor = 1;
    for (size_t i = 0; i < factors.size(); ++i) {
        int f = factors[i];
        cur = (f == 1 && i == 0) ? grey : cuda_downsample(cur, f);
        abs_factor *= f;
        pyr.levels.push_back(cur);
        pyr.abs_factors.push_back(abs_factor);
    }
    return pyr;
}

Image compute_gradients(const Image& grey) {
    int gh = grey.h - 1, gw = grey.w - 1;
    if (gh < 1 || gw < 1) return Image(0, 0, 2);
    Image grad(gh, gw, 2);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 tl = grey.at(y, x),     tr = grey.at(y, x + 1);
            f32 bl = grey.at(y + 1, x), br = grey.at(y + 1, x + 1);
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
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            for (int ch = 0; ch < src.c; ++ch) {
                f32 acc = 0.f;
                for (int i = -radius; i <= radius; ++i) {
                    int xx = (int)clampf((f32)(x + i), 0.f, (f32)(src.w - 1));
                    acc += k[i + radius] * src.at(y, xx, ch);
                }
                tmp.at(y, x, ch) = acc;
            }
        }
    }
    Image out(src.h, src.w, src.c);
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < src.w; ++x) {
            for (int ch = 0; ch < src.c; ++ch) {
                f32 acc = 0.f;
                for (int i = -radius; i <= radius; ++i) {
                    int yy = (int)clampf((f32)(y + i), 0.f, (f32)(src.h - 1));
                    acc += k[i + radius] * tmp.at(yy, x, ch);
                }
                out.at(y, x, ch) = acc;
            }
        }
    }
    return out;
}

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

void pad_grey_to_size(const Image& grey, int target_h, int target_w, Image& out) {
    out = Image(target_h, target_w, 1);
    for (int y = 0; y < target_h; ++y) {
        for (int x = 0; x < target_w; ++x)
            out.at(y, x) = grey.at(y % grey.h, x % grey.w);
    }
}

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
            gradx.at(y, x) = -sample(y, x - 1) + sample(y, x + 1);
            grady.at(y, x) = -sample(y - 1, x) + sample(y + 1, x);
        }
    }
}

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
