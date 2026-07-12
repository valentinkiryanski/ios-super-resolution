#pragma once
#include "types.h"
#include <complex>
#include <vector>

namespace hhsr {

using c64 = std::complex<float>;

// In-place 1D complex FFT (forward or inverse). Uses vDSP on Apple.
void fft1d(std::vector<c64>& a, bool inverse);

// fftshift / ifftshift for 1D buffers (length n).
void fftshift1d(std::vector<c64>& a);
void ifftshift1d(std::vector<c64>& a);

// Python utils_image FFT-grey: zero outer quarter of spectrum each axis.
void fft_lowpass_1d(std::vector<c64>& a);

// Separable 2D complex FFT (same math as torch.fft.fft2 / ifft2).
void fft2d(std::vector<c64>& data, int h, int w, bool inverse, int num_threads = 0);

// utils_image.py fft_lowpass on a full-resolution grey image.
void fft_lowpass_2d(Image& img, int num_threads = 0);

} // namespace hhsr
