#include "stages.h"
#include "fft_util.h"
#include "parallel.h"
#include <cmath>
#include <vector>
#include <algorithm>

namespace hhsr {

namespace {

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

static Image convolve_separable(const Image& src, const std::vector<f32>& k, int num_threads) {
    int radius = (int)k.size() / 2;
    Image tmp(src.h, src.w, 1), out(src.h, src.w, 1);
    parallel_rows(src.h, num_threads, [&](int y) {
        for (int x = 0; x < src.w; ++x) {
            f32 acc = 0.f;
            for (int i = -radius; i <= radius; ++i) {
                int xx = (int)clampf((f32)(x + i), 0.f, (f32)(src.w - 1));
                acc += k[(size_t)(i + radius)] * src.at(y, xx);
            }
            tmp.at(y, x) = acc;
        }
    });
    parallel_rows(src.h, num_threads, [&](int y) {
        for (int x = 0; x < src.w; ++x) {
            f32 acc = 0.f;
            for (int i = -radius; i <= radius; ++i) {
                int yy = (int)clampf((f32)(y + i), 0.f, (f32)(src.h - 1));
                acc += k[(size_t)(i + radius)] * tmp.at(yy, x);
            }
            out.at(y, x) = acc;
        }
    });
    return out;
}

// utils_image.py cuda_downsample with scipy Gaussian kernel.
static Image cuda_downsample(const Image& src, int factor, int num_threads) {
    if (factor <= 1) return src;
    f32 sigma = 0.5f * factor;
    int radius = (int)(4.f * sigma + 0.5f);
    auto k = gaussian_kernel1d(sigma, radius);
    std::vector<f32> k_rev = k;
    std::reverse(k_rev.begin(), k_rev.end());
    Image filtered = convolve_separable(src, k_rev, num_threads);
    int dh = src.h / factor, dw = src.w / factor;
    Image out(dh, dw, 1);
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
            out.at(y, x) = filtered.at(y * factor, x * factor);
    return out;
}

// Separable [1,2,1]/4 binomial blur (two passes). Low RAM, parallel; approximates
// Python fft_lowpass stopband on full-res align grey for mobile targets.
static void binomial_blur_separable(Image& img, int num_threads) {
    const int h = img.h, w = img.w;
    Image tmp(h, w, 1);
    auto pass = [&](Image& dst, const Image& src) {
        parallel_rows(h, num_threads, [&](int y) {
            for (int x = 0; x < w; ++x) {
                f32 l = src.at(y, std::max(0, x - 1));
                f32 c = src.at(y, x);
                f32 r = src.at(y, std::min(w - 1, x + 1));
                dst.at(y, x) = 0.25f * l + 0.5f * c + 0.25f * r;
            }
        });
        parallel_rows(h, num_threads, [&](int y) {
            for (int x = 0; x < w; ++x) {
                f32 u = dst.at(std::max(0, y - 1), x);
                f32 c = dst.at(y, x);
                f32 d = dst.at(std::min(h - 1, y + 1), x);
                img.at(y, x) = 0.25f * u + 0.5f * c + 0.25f * d;
            }
        });
    };
    pass(tmp, img);
    pass(tmp, img);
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

Image compute_grey_align(const Image& raw, bool bayer_mode, int num_threads,
                         bool use_fft_lowpass) {
    // For bayer: first decimate 2x2 quads → proper half-res grey values.
    // Never copy raw Bayer pixels directly; ICA on raw Bayer data tracks
    // color aliasing rather than scene edges.
    Image grey = compute_grey_decimate(raw, bayer_mode);
    // Lowpass on the half-res grey image.
    // FFT lowpass: spectrum = (h/2)*(w/2)*8 bytes ≈ 24 MB for 12 MP — safe.
    // Binomial: near-zero RAM, weaker stopband.
    if (use_fft_lowpass)
        fft_lowpass_2d(grey, num_threads);
    else
        binomial_blur_separable(grey, num_threads);
    return grey;
}

Pyramid build_pyramid(const Image& grey, const std::vector<int>& factors, int num_threads) {
    Pyramid pyr;
    Image cur = grey;
    int abs_factor = 1;
    for (size_t i = 0; i < factors.size(); ++i) {
        int f = factors[i];
        cur = (f == 1 && i == 0) ? grey : cuda_downsample(cur, f, num_threads);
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

void compute_gradients_sobel_same(const Image& grey, Image& gradx, Image& grady, int num_threads) {
    gradx = Image(grey.h, grey.w, 1);
    grady = Image(grey.h, grey.w, 1);
    const int h = grey.h, w = grey.w;
    parallel_rows(h, num_threads, [&](int y) {
        for (int x = 0; x < w; ++x) {
            int xm = (int)clampf((f32)(x - 1), 0.f, (f32)(w - 1));
            int xp = (int)clampf((f32)(x + 1), 0.f, (f32)(w - 1));
            int ym = (int)clampf((f32)(y - 1), 0.f, (f32)(h - 1));
            int yp = (int)clampf((f32)(y + 1), 0.f, (f32)(h - 1));
            gradx.at(y, x) = -grey.at(y, xm) + grey.at(y, xp);
            grady.at(y, x) = -grey.at(y, ym) + grey.at(yp, x);
        }
    });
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
