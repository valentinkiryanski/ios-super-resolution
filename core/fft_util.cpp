#include "fft_util.h"
#include <cmath>
#include <algorithm>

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

static DftSetupPair& dft_cache(int n) {
    static std::unordered_map<int, DftSetupPair> cache;
    auto& pair = cache[n];
    if (!pair.fwd)
        pair.fwd = vDSP_DFT_zop_CreateSetup(nullptr, (vDSP_Length)n, vDSP_DFT_FORWARD);
    if (!pair.inv)
        pair.inv = vDSP_DFT_zop_CreateSetup(nullptr, (vDSP_Length)n, vDSP_DFT_INVERSE);
    return pair;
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
    std::vector<float> re(n), im(n), re_out(n), im_out(n);
    for (int i = 0; i < n; ++i) {
        re[i] = a[i].real();
        im[i] = a[i].imag();
    }
    vDSP_DFT_Setup setup = inverse ? dft_cache(n).inv : dft_cache(n).fwd;
    if (setup) {
        vDSP_DFT_Execute(setup, re.data(), im.data(), re_out.data(), im_out.data());
        if (inverse) {
            float inv = 1.f / (float)n;
            vDSP_vsmul(re_out.data(), 1, &inv, re_out.data(), 1, (vDSP_Length)n);
            vDSP_vsmul(im_out.data(), 1, &inv, im_out.data(), 1, (vDSP_Length)n);
        }
        for (int i = 0; i < n; ++i)
            a[i] = c64(re_out[i], im_out[i]);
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

} // namespace hhsr
