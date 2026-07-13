#include "fft.h"

#include <cmath>
#include <mutex>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace hhsr {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline bool is_pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

inline int next_pow2(int n) {
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

// Power-of-two FFT (in place, unnormalized). sign < 0 -> forward (e^{-i}),
// sign > 0 -> inverse direction (e^{+i}). No 1/N scaling is applied here.
#ifdef __APPLE__

FFTSetup g_setup = nullptr;
vDSP_Length g_log2max = 0;

void ensure_setup(vDSP_Length log2n) {
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    if (!g_setup || log2n > g_log2max) {
        if (g_setup) vDSP_destroy_fftsetup(g_setup);
        g_setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
        g_log2max = log2n;
    }
}

void fft_pow2_raw(std::vector<cf>& a, int sign) {
    const int n = (int)a.size();
    if (n <= 1) return;
    vDSP_Length log2n = 0;
    while ((1 << log2n) < n) ++log2n;
    ensure_setup(log2n);

    std::vector<float> re(n), im(n);
    for (int i = 0; i < n; ++i) { re[i] = a[i].real(); im[i] = a[i].imag(); }
    DSPSplitComplex sc{re.data(), im.data()};
    // vDSP forward uses e^{-i} (sign -1); inverse uses e^{+i}; both unnormalized.
    vDSP_fft_zip(g_setup, &sc, 1, log2n,
                 sign < 0 ? kFFTDirection_Forward : kFFTDirection_Inverse);
    for (int i = 0; i < n; ++i) a[i] = cf(re[i], im[i]);
}

#else // portable radix-2 Cooley-Tukey

void fft_pow2_raw(std::vector<cf>& a, int sign) {
    const int n = (int)a.size();
    if (n <= 1) return;
    // Bit-reversal permutation.
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = sign * 2.0 * kPi / len;
        cf wlen((float)std::cos(ang), (float)std::sin(ang));
        for (int i = 0; i < n; i += len) {
            cf w(1.f, 0.f);
            for (int k = 0; k < len / 2; ++k) {
                cf u = a[i + k];
                cf v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

#endif

// Bluestein's algorithm for arbitrary length (in place, unnormalized). sign has
// the same meaning as fft_pow2_raw.
void fft_bluestein(std::vector<cf>& a, int sign) {
    const int n = (int)a.size();
    if (n <= 1) return;
    const int m = next_pow2(2 * n - 1);

    // Chirp w[k] = exp(sign * i * pi * k^2 / n). Reduce k^2 mod 2n to preserve
    // precision for large k.
    std::vector<cf> w(n);
    for (int k = 0; k < n; ++k) {
        long long kk = ((long long)k * k) % (2LL * n);
        double ang = sign * kPi * (double)kk / (double)n;
        w[k] = cf((float)std::cos(ang), (float)std::sin(ang));
    }

    std::vector<cf> A(m, cf(0.f, 0.f)), B(m, cf(0.f, 0.f));
    for (int k = 0; k < n; ++k) A[k] = a[k] * w[k];
    B[0] = std::conj(w[0]);
    for (int k = 1; k < n; ++k) {
        cf v = std::conj(w[k]);
        B[k] = v;
        B[m - k] = v;
    }

    fft_pow2_raw(A, -1);
    fft_pow2_raw(B, -1);
    for (int i = 0; i < m; ++i) A[i] *= B[i];
    fft_pow2_raw(A, +1);            // inverse-direction, still unnormalized
    const float inv_m = 1.f / (float)m;
    for (int k = 0; k < n; ++k) a[k] = A[k] * inv_m * w[k];
}

// Roll (torch.roll semantics: result[(i+s) % n] = x[i]) on both axes.
void roll2d(std::vector<cf>& d, int H, int W, int sy, int sx) {
    sy = ((sy % H) + H) % H;
    sx = ((sx % W) + W) % W;
    if (sy == 0 && sx == 0) return;
    std::vector<cf> t((size_t)H * W);
    for (int y = 0; y < H; ++y) {
        int ny = (y + sy) % H;
        for (int x = 0; x < W; ++x) {
            int nx = (x + sx) % W;
            t[(size_t)ny * W + nx] = d[(size_t)y * W + x];
        }
    }
    d.swap(t);
}

} // namespace

void fft_1d(std::vector<cf>& a, bool inverse) {
    const int n = (int)a.size();
    if (n <= 1) return;
    const int sign = inverse ? +1 : -1;
    if (is_pow2(n)) fft_pow2_raw(a, sign);
    else            fft_bluestein(a, sign);
    if (inverse) {
        const float s = 1.f / (float)n;
        for (auto& x : a) x *= s;
    }
}

void fft_2d(std::vector<cf>& data, int h, int w, bool inverse) {
    std::vector<cf> line;
    line.resize(w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) line[x] = data[(size_t)y * w + x];
        fft_1d(line, inverse);
        for (int x = 0; x < w; ++x) data[(size_t)y * w + x] = line[x];
    }
    line.resize(h);
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) line[y] = data[(size_t)y * w + x];
        fft_1d(line, inverse);
        for (int y = 0; y < h; ++y) data[(size_t)y * w + x] = line[y];
    }
}

Image fft_grey_lowpass(const Image& raw) {
    const int H = raw.h, W = raw.w;
    Image out(H, W, 1);
    if (H <= 0 || W <= 0) return out;

    std::vector<cf> d((size_t)H * W);
    for (int i = 0; i < H * W; ++i) d[i] = cf(raw.data[i], 0.f);

    fft_2d(d, H, W, /*inverse=*/false);

    // fftshift (roll by H/2, W/2), zero the outer quarter on each side, then
    // ifftshift (roll by H-H/2, W-W/2), exactly like compute_grey_images("FFT").
    roll2d(d, H, W, H / 2, W / 2);
    const int hy = H / 4, wx = W / 4;
    for (int y = 0; y < H; ++y) {
        const bool row_zero = (y < hy) || (y >= H - hy);
        for (int x = 0; x < W; ++x) {
            if (row_zero || x < wx || x >= W - wx) d[(size_t)y * W + x] = cf(0.f, 0.f);
        }
    }
    roll2d(d, H, W, H - H / 2, W - W / 2);

    fft_2d(d, H, W, /*inverse=*/true);

    for (int i = 0; i < H * W; ++i) out.data[i] = d[i].real();
    return out;
}

} // namespace hhsr
