#pragma once
//
// FFT utilities used by the Handheld Multi-Frame Super-Resolution pipeline.
//
// Provides:
//  - arbitrary-size FFT (numpy/torch backward normalization)
//  - FFT grayscale low-pass
//  - FFT L2 block matching correlation
//

#include "types.h"

#include <complex>
#include <vector>

namespace hhsr {

using cf = std::complex<float>;


// -------------------------------------------------------------------------
// Generic FFT
// -------------------------------------------------------------------------

// In-place 1D FFT.
// inverse=false:
//      forward transform, unnormalized
// inverse=true:
//      inverse transform, scaled by 1/N
void fft_1d(std::vector<cf>& a, bool inverse);


// In-place 2D FFT.
// Data layout:
//      row-major [h,w]
// Matches:
//      torch.fft.fft2(...)
//      torch.fft.ifft2(...)
//
// Default normalization:
//      "backward"
void fft_2d(std::vector<cf>& data,
            int h,
            int w,
            bool inverse);


// -------------------------------------------------------------------------
// Python alignment FFT grey generation
// -------------------------------------------------------------------------

// Equivalent to Python:
//
// fft2
// fftshift
// remove outer quarters of spectrum
// ifftshift
// ifft2
//
// Used for:
//     grey_method = FFT
//
Image fft_grey_lowpass(const Image& raw);



// -------------------------------------------------------------------------
// FFT L2 block matching
// -------------------------------------------------------------------------

// Computes the correlation surface:
//
//      corr = IFFT( FFT(A) * conj(FFT(B)) )
//
// Equivalent to:
//
// torch.fft.irfft2(
//      torch.fft.rfft2(A) *
//      torch.conj(torch.fft.rfft2(B))
// )
//
// Result has size h*w.
std::vector<f32> fft_cross_correlation(
        const std::vector<f32>& a,
        const std::vector<f32>& b,
        int h,
        int w);


// Extract the best integer displacement from an FFT correlation map.
//
// Python block matching searches offsets:
//      [-radius,+radius]
//
// Returns:
//      dx,dy
//
// minimizing L2 distance.
void fft_find_best_shift(
        const Image& ref_tile,
        const Image& moving,
        int ox,
        int oy,
        int tile_size,
        int search_radius,
        int& best_dx,
        int& best_dy);



} // namespace hhsr