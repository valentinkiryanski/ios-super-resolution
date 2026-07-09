#include "stages.h"
#include "parallel.h"
#include <cmath>
#include <complex>
#include <vector>
#include <algorithm>

namespace hhsr {

namespace {

using c64 = std::complex<f32>;

static void fft1d(std::vector<c64>& a, bool inverse) {
    const int n = (int)a.size();
    if (n <= 1) return;

    // Radix-2 Cooley-Tukey when possible; otherwise direct DFT.
    if ((n & (n - 1)) == 0) {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (int len = 2; len <= n; len <<= 1) {
            f32 ang = (inverse ? 1.f : -1.f) * (2.f * (f32)M_PI / len);
            c64 wlen(std::cos(ang), std::sin(ang));
            for (int i = 0; i < n; i += len) {
                c64 w(1.f, 0.f);
                for (int j = 0; j < len / 2; ++j) {
                    c64 u = a[i + j];
                    c64 v = a[i + j + len / 2] * w;
                    a[i + j] = u + v;
                    a[i + j + len / 2] = u - v;
                    w *= wlen;
                }
            }
        }
        if (inverse) {
            f32 inv = 1.f / (f32)n;
            for (auto& v : a) v *= inv;
        }
        return;
    }

    std::vector<c64> out(n);
    for (int k = 0; k < n; ++k) {
        c64 sum(0.f, 0.f);
        f32 ang_base = (inverse ? 1.f : -1.f) * (2.f * (f32)M_PI * k / n);
        for (int t = 0; t < n; ++t)
            sum += a[t] * c64(std::cos(ang_base * t), std::sin(ang_base * t));
        out[k] = sum;
    }
    if (inverse) {
        f32 inv = 1.f / (f32)n;
        for (int k = 0; k < n; ++k) out[k] *= inv;
    }
    a.swap(out);
}

static void fft2d(std::vector<c64>& data, int h, int w, bool inverse) {
    std::vector<c64> row(w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) row[x] = data[(size_t)y * w + x];
        fft1d(row, inverse);
        for (int x = 0; x < w; ++x) data[(size_t)y * w + x] = row[x];
    }
    row.assign(h, c64(0.f, 0.f));
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) row[y] = data[(size_t)y * w + x];
        fft1d(row, inverse);
        for (int y = 0; y < h; ++y) data[(size_t)y * w + x] = row[y];
    }
}

static void fftshift2d(std::vector<c64>& data, int h, int w) {
    auto swap_quad = [&](int y0, int x0, int y1, int x1) {
        for (int y = 0; y < h / 2; ++y) {
            for (int x = 0; x < w / 2; ++x) {
                std::swap(data[(size_t)(y0 + y) * w + (x0 + x)],
                          data[(size_t)(y1 + y) * w + (x1 + x)]);
            }
        }
    };
    swap_quad(0, 0, h / 2, w / 2);
    swap_quad(0, w / 2, h / 2, 0);
}

static f32 tile_sum_sq(const std::vector<f32>& patch, int stride, int y0, int x0, int tile) {
    f32 s = 0.f;
    for (int y = 0; y < tile; ++y)
        for (int x = 0; x < tile; ++x) {
            f32 v = patch[(size_t)(y0 + y) * stride + (x0 + x)];
            s += v * v;
        }
    return s;
}

} // namespace

void block_match_l2_fft(const Image& ref_lvl, const Image& moving_lvl,
                        FlowField& flow, int tile_size, int search_radius,
                        int num_threads) {
    const int ny = flow.ny, nx = flow.nx;
    const int p = tile_size;
    const int r = search_radius;
    const int search_size = 2 * r + p;
    const int corr_size = 2 * r + 1;

    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 gx = flow.dx(ty, tx), gy = flow.dy(ty, tx);
            int igx = (int)std::lround(gx), igy = (int)std::lround(gy);

            // Reference tile + zero padding (matches torch pad on unfolded tiles).
            std::vector<f32> ref_patch((size_t)search_size * search_size, 0.f);
            int ref_y0 = ty * p, ref_x0 = tx * p;
            for (int y = 0; y < search_size; ++y) {
                for (int x = 0; x < search_size; ++x) {
                    int ry = ref_y0 + y - r, rx = ref_x0 + x - r;
                    if (ref_lvl.inside(ry, rx))
                        ref_patch[(size_t)y * search_size + x] = ref_lvl.at(ry, rx);
                }
            }

            std::vector<c64> ref_fft((size_t)search_size * search_size);
            for (int i = 0; i < search_size * search_size; ++i)
                ref_fft[i] = c64(ref_patch[i], 0.f);
            fft2d(ref_fft, search_size, search_size, false);

            // Moving search window centred on the current flow guess.
            std::vector<f32> mov_patch((size_t)search_size * search_size, 0.f);
            int top = ty * p + igy - r, left = tx * p + igx - r;
            for (int y = 0; y < search_size; ++y) {
                for (int x = 0; x < search_size; ++x) {
                    int my = top + y, mx = left + x;
                    my = (int)clampf((f32)my, 0.f, (f32)(moving_lvl.h - 1));
                    mx = (int)clampf((f32)mx, 0.f, (f32)(moving_lvl.w - 1));
                    mov_patch[(size_t)y * search_size + x] = moving_lvl.at(my, mx);
                }
            }

            std::vector<c64> mov_fft((size_t)search_size * search_size);
            for (int i = 0; i < search_size * search_size; ++i)
                mov_fft[i] = c64(mov_patch[i], 0.f);
            fft2d(mov_fft, search_size, search_size, false);

            std::vector<c64> corr((size_t)search_size * search_size);
            for (int i = 0; i < search_size * search_size; ++i)
                corr[i] = std::conj(ref_fft[i]) * mov_fft[i];
            fft2d(corr, search_size, search_size, true);
            fftshift2d(corr, search_size, search_size);

            int pre = corr_size;
            int crop = (search_size - 1 - pre) / 2;
            int y0 = crop + 1, x0 = crop + 1;

            f32 best = 1e30f;
            int best_dx = 0, best_dy = 0;
            for (int dy = 0; dy < corr_size; ++dy) {
                for (int dx = 0; dx < corr_size; ++dx) {
                    f32 cval = corr[(size_t)(y0 + dy) * search_size + (x0 + dx)].real();
                    f32 l2 = tile_sum_sq(mov_patch, search_size, dy, dx, tile_size) - 2.f * cval;
                    if (l2 < best) { best = l2; best_dx = dx; best_dy = dy; }
                }
            }
            flow.dx(ty, tx) = gx + (f32)(best_dx - r);
            flow.dy(ty, tx) = gy + (f32)(best_dy - r);
        }
    });
}

} // namespace hhsr
