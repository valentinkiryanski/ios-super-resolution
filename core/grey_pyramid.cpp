#include "stages.h"
#include "parallel.h"
#include "fft.h"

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

// Separable [1,2,1]/4 blur, two passes. Low-cost low-pass before alignment.
[[maybe_unused]] static void binomial_blur_separable(Image& img, int num_threads) {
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

Image compute_grey_align(const Image& raw, bool bayer_mode, int num_threads) {
    (void)num_threads;
    // Python parity (grey_method: FFT): the alignment grey is the full-resolution
    // FFT ideal low-pass of the raw Bayer frame (Alg. 3). In grey mode the raw is
    // already single-channel and is used directly.
    if (!bayer_mode) return raw;
    return fft_grey_lowpass(raw);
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
            // kernels.py builds the gradient from two separable [-0.5,0.5] /
            // [0.5,0.5] convs, giving a net factor of 0.25 (not 0.5): a 0.5
            // horizontal difference averaged over the two rows, and likewise
            // for the vertical component. Matching this factor keeps the
            // structure-tensor eigenvalues (and hence D = 1 - sqrt(l1)/D_tr +
            // D_th) numerically equal to Python.
            grad.at(y, x, 0) = 0.25f * ((tr - tl) + (br - bl));
            grad.at(y, x, 1) = 0.25f * ((bl - tl) + (br - tr));
        }
    }
    return grad;
}

Image compute_gradients_sobel(const Image& grey) {
    if (grey.h < 1 || grey.w < 1) return Image(0, 0, 2);
    Image grad(grey.h, grey.w, 2);
    for (int y = 0; y < grey.h; ++y) {
        for (int x = 0; x < grey.w; ++x) {
            f32 l = (x > 0) ? grey.at(y, x - 1) : 0.f;
            f32 r = (x + 1 < grey.w) ? grey.at(y, x + 1) : 0.f;
            f32 u = (y > 0) ? grey.at(y - 1, x) : 0.f;
            f32 d = (y + 1 < grey.h) ? grey.at(y + 1, x) : 0.f;
            grad.at(y, x, 0) = r - l;
            grad.at(y, x, 1) = d - u;
        }
    }
    return grad;
}

// ICA.py init_ica: F.conv2d(..., SOBEL_X/Y, padding='same').
void compute_sobel_grad_same(const Image& grey, Image& gradx, Image& grady) {
    gradx = Image(grey.h, grey.w, 1);
    grady = Image(grey.h, grey.w, 1);
    for (int y = 0; y < grey.h; ++y) {
        for (int x = 0; x < grey.w; ++x) {
            f32 l = grey.at(y, std::max(0, x - 1));
            f32 r = grey.at(y, std::min(grey.w - 1, x + 1));
            f32 u = grey.at(std::max(0, y - 1), x);
            f32 d = grey.at(std::min(grey.h - 1, y + 1), x);
            gradx.at(y, x) = r - l;
            grady.at(y, x) = d - u;
        }
    }
}

// alignment.py init_alignment: F.pad(..., mode='circular') bottom/right only.
Image circular_pad_br(const Image& img, int pad_bottom, int pad_right) {
    if (pad_bottom == 0 && pad_right == 0) return img;
    int oh = img.h + pad_bottom, ow = img.w + pad_right;
    Image out(oh, ow, img.c);
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            for (int c = 0; c < img.c; ++c)
                out.at(y, x, c) = img.at(y % img.h, x % img.w, c);
        }
    }
    return out;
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

} // namespace hhsr
