#pragma once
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

} // namespace hhsr
