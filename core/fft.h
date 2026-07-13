#pragma once
//
// Arbitrary-size FFT used to reproduce the Python reference's frequency-domain
// stages exactly (grey_method: FFT low-pass, and FFT-based L2 block matching).
//
// Normalization matches numpy / torch (norm="backward"): the forward transform
// is unnormalized and the inverse is scaled by 1/N. Power-of-two transforms are
// delegated to Accelerate/vDSP on Apple platforms and fall back to a portable
// radix-2 implementation elsewhere; arbitrary lengths use Bluestein's algorithm
// on top of the power-of-two transform.
//
#include "types.h"
#include <complex>
#include <vector>

namespace hhsr {

using cf = std::complex<float>;

// In-place 1D FFT of arbitrary length. inverse=false -> forward (sign -1,
// unnormalized); inverse=true -> inverse (sign +1, scaled by 1/N).
void fft_1d(std::vector<cf>& a, bool inverse);

// In-place 2D FFT on row-major [h,w] complex data (rows then columns). Matches
// torch.fft.fft2 / ifft2 with the default backward normalization.
void fft_2d(std::vector<cf>& data, int h, int w, bool inverse);

// Alg. 3 (ComputeGrayscaleImage, grey_method: FFT): full-resolution ideal
// low-pass that keeps the central half of the spectrum on each axis. Mirrors
// compute_grey_images(..., "FFT"): fft2 -> fftshift -> zero the outer quarter
// on every side -> ifftshift -> ifft2 -> real. Input must be single channel.
Image fft_grey_lowpass(const Image& raw);

} // namespace hhsr
