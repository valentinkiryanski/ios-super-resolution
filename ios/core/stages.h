#pragma once
//
// Declarations for each pipeline stage, mirroring the modules of the Python
// reference (grey/pyramid, alignment, robustness, kernels, merge).
//
#include "types.h"
#include "fft_util.h"
#include <vector>

namespace hhsr {

// ---- grey_pyramid.cpp ---------------------------------------------------
// Bayer -> grey by averaging each 2x2 quad (the "decimate" method). Output is
// half-resolution in each axis. For grey_mode the input is returned as-is.
Image compute_grey_decimate(const Image& raw, bool bayer_mode);

// Full-res low-pass grey for alignment. Default: binomial (mobile-safe); set
// Produces half-res grey (bayer 2x2 decimate) then applies lowpass.
// fft_lowpass=true: matches Python grey_method="FFT" quality; spectrum is
// ~24 MB at half-res (safe on iPhone 15). fft_lowpass=false: binomial blur.
Image compute_grey_align(const Image& raw, bool bayer_mode, int num_threads,
                         bool fft_lowpass = false);

// Circular pad (right/bottom) so tile grids divide evenly (alignment.py).
Image pad_grey_circular(const Image& grey, int tile_size);

// Pad grey to an exact size with circular wrap (moving frame vs ref pyramid).
void pad_grey_to_size(const Image& grey, int target_h, int target_w, Image& out);

// Coarse-to-fine Gaussian pyramid. levels[0] is the finest (== input).
struct Pyramid { std::vector<Image> levels; std::vector<int> abs_factors; };
Pyramid build_pyramid(const Image& grey, const std::vector<int>& factors, int num_threads = 0);

// Central-difference gradients of a grey image -> [h-? , w-?, 2] packed image.
Image compute_gradients(const Image& grey);

// Sobel gradients with same-size output (ICA.py init_ica).
void compute_gradients_sobel_same(const Image& grey, Image& gradx, Image& grady, int num_threads = 0);

// Per-tile Hessian from Sobel gradients.
TileHessian compute_tile_hessian(const Image& gradx, const Image& grady, int tile_size,
                                 int num_threads);

// Separable Gaussian blur (used for robustness guide + optional smoothing).
Image gaussian_blur(const Image& src, float sigma);

// ---- align.cpp ----------------------------------------------------------
// Reference-side alignment prep (Alg. 2 init). Caches pyramid, per-level
// Hessians/Sobel gradients, and ref tile FFTs for L2 levels (computed once).
struct AlignmentRef {
    Pyramid pyramid;
    std::vector<TileHessian> hessians; // index matches pyramid.levels (0 = finest)
    std::vector<Image> gradx_levels;
    std::vector<Image> grady_levels;
    std::vector<std::vector<std::vector<c64>>> ref_l2_ffts; // [level][tile], empty if L1
    int finest_tile_size = 16;
    bool full_res_grey = false; // true only when align grey matches raw resolution
};

AlignmentRef init_alignment(const Image& ref_grey, const Config& cfg);

// Full Alg. 2 registration for one comparison frame.
FlowField align_frame(const AlignmentRef& aref, const Image& moving_grey, const Config& cfg);

// FFT L2 block matching for one pyramid level (block_matching.py).
void precompute_ref_l2_ffts(const Image& ref_lvl, int tile_size, int search_radius,
                            std::vector<std::vector<c64>>& out, int num_threads);

void block_match_l2_fft(const Image& ref_lvl, const Image& moving_lvl,
                        FlowField& flow, int tile_size, int search_radius,
                        int num_threads,
                        const std::vector<std::vector<c64>>* ref_fft_cache = nullptr);

// Legacy whole-pyramid entry (in-memory pipeline).
FlowField align(const Pyramid& ref_pyr, const Image& ref_grey,
                const Image& moving_grey, const Config& cfg,
                int tile_size);

// ---- robustness.cpp -----------------------------------------------------
struct RefStats { Image means; Image stds; }; // both [gh, gw, ch]
RefStats init_robustness(const Image& ref_raw, const Config& cfg);

// Robustness mask R, one value per raw pixel of the reference. [h, w, 1].
Image compute_robustness(const Image& comp_raw, const RefStats& ref_stats,
                         const FlowField& flow, int tile_size, const Config& cfg);

// ---- kernels.cpp --------------------------------------------------------
// Alg. 5: per-grey-pixel steerable covariance matrices for image `raw`.
CovField estimate_kernels(const Image& raw, const Config& cfg);

// ---- merge.cpp ----------------------------------------------------------
// Alg. 4 / Alg. 11 accumulation. num_band/den_band cover output rows
// [y0, y0 + num_band.h) at the full output width; local row i maps to global
// output row (y0 + i). This lets the pipeline process the (huge) output in
// bounded-memory horizontal bands.
void merge_comp_band(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                     const Image& robustness, int tile_size,
                     Image& num_band, Image& den_band, int y0, const Config& cfg);

void merge_ref_band(const Image& ref_raw, const CovField& covs,
                    Image& num_band, Image& den_band, int y0, const Config& cfg,
                    const Image* acc_rob = nullptr);

// Whole-image convenience wrappers (num/den are full [Hs, Ws, nch]).
void merge_comp(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                const Image& robustness, int tile_size,
                Image& num, Image& den, const Config& cfg);
void merge_ref(const Image& ref_raw, const CovField& covs,
               Image& num, Image& den, const Config& cfg,
               const Image* acc_rob = nullptr);

} // namespace hhsr
