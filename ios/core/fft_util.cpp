#include "fft_util.h"
#include "parallel.h"
#include <cmath>
#include <algorithm>
#include <mutex>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <unordered_map>
#endif

namespace hhsr {

namespace {

#ifdef __APPLE__
struct DftSetupPair {
    vDSP_DFT_Setup fwd = nullptr;
    vDSP_DFT_Setup inv = nullptr;
};

// Returns the vDSP DFT setup for length n. Protected by a mutex because
// parallel_rows dispatches multiple threads that may all call this for the
// same n on the first image (the map insert is not thread-safe otherwise).
// Returns by value (pointer copy) so the caller holds no reference into the
// map, which could be invalidated by a later rehash.
static vDSP_DFT_Setup get_dft_setup(int n, bool inverse) {
    static std::mutex mtx;
    static std::unordered_map<int, DftSetupPair> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto& pair = cache[n];
    if (!pair.fwd)
        pair.fwd = vDSP_DFT_zop_CreateSetup(nullptr, (vDSP_Length)n, vDSP_DFT_FORWARD);
    if (!pair.inv)
        pair.inv = vDSP_DFT_zop_CreateSetup(nullptr, (vDSP_Length)n, vDSP_DFT_INVERSE);
    return inverse ? pair.inv : pair.fwd;
}
#endif

static void fft1d_naive(std::vector<c64>& a, bool inverse) {
    const int n = (int)a.size();
    if (n <= 1) return;

    if ((n & (n - 1)) == 0) {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (int len = 2; len <= n; len <<= 1) {
            float ang = (inverse ? 1.f : -1.f) * (2.f * (float)M_PI / len);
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
            float inv = 1.f / (float)n;
            for (auto& v : a) v *= inv;
        }
        return;
    }

    std::vector<c64> out(n);
    for (int k = 0; k < n; ++k) {
        c64 sum(0.f, 0.f);
        float ang_base = (inverse ? 1.f : -1.f) * (2.f * (float)M_PI * k / n);
        for (int t = 0; t < n; ++t)
            sum += a[t] * c64(std::cos(ang_base * t), std::sin(ang_base * t));
        out[k] = sum;
    }
    if (inverse) {
        float inv = 1.f / (float)n;
        for (int k = 0; k < n; ++k) out[k] *= inv;
    }
    a.swap(out);
}

} // namespace

void fft1d(std::vector<c64>& a, bool inverse) {
    const int n = (int)a.size();
    if (n <= 1) return;

#ifdef __APPLE__
    thread_local std::vector<float> re, im, re_out, im_out;
    if ((int)re.size() < n) {
        re.resize((size_t)n);
        im.resize((size_t)n);
        re_out.resize((size_t)n);
        im_out.resize((size_t)n);
    }
    for (int i = 0; i < n; ++i) {
        re[(size_t)i] = a[i].real();
        im[(size_t)i] = a[i].imag();
    }
    vDSP_DFT_Setup setup = get_dft_setup(n, inverse);
    if (setup) {
        vDSP_DFT_Execute(setup, re.data(), im.data(), re_out.data(), im_out.data());
        if (inverse) {
            float inv = 1.f / (float)n;
            vDSP_vsmul(re_out.data(), 1, &inv, re_out.data(), 1, (vDSP_Length)n);
            vDSP_vsmul(im_out.data(), 1, &inv, im_out.data(), 1, (vDSP_Length)n);
        }
        for (int i = 0; i < n; ++i)
            a[i] = c64(re_out[(size_t)i], im_out[(size_t)i]);
        return;
    }
#endif
    fft1d_naive(a, inverse);
}

void fftshift1d(std::vector<c64>& a) {
    const int n = (int)a.size();
    int h = n / 2;
    for (int i = 0; i < h; ++i)
        std::swap(a[i], a[i + h]);
}

void ifftshift1d(std::vector<c64>& a) {
    fftshift1d(a);
}

void fft_lowpass_1d(std::vector<c64>& a) {
    const int n = (int)a.size();
    if (n < 4) return;
    fft1d(a, false);
    fftshift1d(a);
    int z = n / 4;
    for (int i = 0; i < z; ++i) {
        a[i] = c64(0.f, 0.f);
        a[n - 1 - i] = c64(0.f, 0.f);
    }
    ifftshift1d(a);
    fft1d(a, true);
}

// Operate on power-of-2 padded spectrum. Thread-local scratch row/col
// vectors eliminate per-row heap allocations during parallel passes.
void fft2d(std::vector<c64>& data, int h, int w, bool inverse, int num_threads) {
    if (h <= 0 || w <= 0) return;
    parallel_rows(h, num_threads, [&](int y) {
        thread_local std::vector<c64> row;
        row.resize((size_t)w);
        for (int x = 0; x < w; ++x) row[(size_t)x] = data[(size_t)y * w + x];
        fft1d(row, inverse);
        for (int x = 0; x < w; ++x) data[(size_t)y * w + x] = row[(size_t)x];
    });
    parallel_rows(w, num_threads, [&](int x) {
        thread_local std::vector<c64> col;
        col.resize((size_t)h);
        for (int y = 0; y < h; ++y) col[(size_t)y] = data[(size_t)y * w + x];
        fft1d(col, inverse);
        for (int y = 0; y < h; ++y) data[(size_t)y * w + x] = col[(size_t)y];
    });
}

void fft_lowpass_2d(Image& img, int num_threads) {
    const int h = img.h, w = img.w;
    if (h < 4 || w < 4) return;

    // vDSP_DFT_zop_CreateSetup only accepts power-of-2 (or 3/5 multiples).
    // Common RAW sizes (e.g. 2016, 1512) contain factor 7, which vDSP does not
    // support, so we pad to the next power-of-2. This makes the FFT fast via
    // vDSP and keeps peak memory ~32 MB at half-res for a 12 MP image.
    auto next_pow2 = [](int n) -> int { int p = 1; while (p < n) p <<= 1; return p; };
    const int ph = next_pow2(h);
    const int pw = next_pow2(w);

    // Zero-padded spectrum (zero-initialized → circular-period extension at edges)
    std::vector<c64> spec((size_t)ph * pw, c64(0.f, 0.f));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            spec[(size_t)y * pw + x] = c64(img.at(y, x), 0.f);

    fft2d(spec, ph, pw, false, num_threads);

    // fftshift, zero outer quarter, ifftshift — matches Python fftshift logic.
    auto fftshift2d = [&](std::vector<c64>& d, int fh, int fw) {
        parallel_rows(fh / 2, num_threads, [&](int y) {
            for (int x = 0; x < fw / 2; ++x) {
                std::swap(d[(size_t)y * fw + x],               d[(size_t)(y + fh/2) * fw + (x + fw/2)]);
                std::swap(d[(size_t)y * fw + (x + fw/2)],      d[(size_t)(y + fh/2) * fw + x]);
            }
        });
    };
    fftshift2d(spec, ph, pw);
    const int zy = ph / 4, zx = pw / 4;
    parallel_rows(zy, num_threads, [&](int y) {
        for (int x = 0; x < pw; ++x) {
            spec[(size_t)y * pw + x]               = c64(0.f, 0.f);
            spec[(size_t)(ph - 1 - y) * pw + x]    = c64(0.f, 0.f);
        }
    });
    parallel_rows(ph, num_threads, [&](int y) {
        for (int x = 0; x < zx; ++x) {
            spec[(size_t)y * pw + x]               = c64(0.f, 0.f);
            spec[(size_t)y * pw + (pw - 1 - x)]    = c64(0.f, 0.f);
        }
    });
    fftshift2d(spec, ph, pw);

    fft2d(spec, ph, pw, true, num_threads);

    // Write result back — only the original image region from the padded output.
    parallel_rows(h, num_threads, [&](int y) {
        for (int x = 0; x < w; ++x)
            img.at(y, x) = spec[(size_t)y * pw + x].real();
    });
}

} // namespace hhsr
