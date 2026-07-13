#pragma once
//
// FFT utilities for Python parity (numpy/torch backward normalization).
//
#include "types.h"
#include <complex>
#include <vector>

namespace hhsr {

using cf = std::complex<float>;

void fft_1d(std::vector<cf>& a, bool inverse);
void fft_2d(std::vector<cf>& data, int h, int w, bool inverse);

// Alg. 3 grey_method: FFT low-pass.
Image fft_grey_lowpass(const Image& raw);

// torch.fft.rfft2 on a real P×P patch -> [P, P/2+1] row-major.
std::vector<cf> rfft2_real_patch(const std::vector<f32>& real, int h, int w);

// torch.fft.irfft2(freq, s=(out_h,out_w)) -> real row-major [out_h*out_w].
std::vector<f32> irfft2_real_patch(const std::vector<cf>& freq, int freq_h, int freq_w,
                                   int out_h, int out_w);

// Python align_lvl_block_matching_L2 for one tile (uses precomputed ref rfft).
// align_dx/dy are the current per-tile flow; returns integer shift (dx,dy) to add.
void block_match_l2_tile(const cf* ref_rfft, int patch_P,
                         const Image& moving, int ty, int tx,
                         int tile_size, int search_radius,
                         f32 align_dx, f32 align_dy,
                         int& out_dx, int& out_dy);

} // namespace hhsr
