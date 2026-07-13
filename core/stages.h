#pragma once
//
// Declarations for each pipeline stage, mirroring the modules of the Python
// reference (grey/pyramid, alignment, robustness, kernels, merge).
//
#include "types.h"
#include "fft.h"
#include <vector>

namespace hhsr {

// ---- grey_pyramid.cpp ---------------------------------------------------
// Bayer -> grey by averaging each 2x2 quad (the "decimate" method). Output is
// half-resolution in each axis. For grey_mode the input is returned as-is.
Image compute_grey_decimate(const Image& raw, bool bayer_mode);
// Full-resolution low-pass grey used for alignment to reduce Bayer zippering.
Image compute_grey_align(const Image& raw, bool bayer_mode, int num_threads);

// Coarse-to-fine Gaussian pyramid. levels[0] is the finest (== input).
struct Pyramid { std::vector<Image> levels; std::vector<int> abs_factors; };
Pyramid build_pyramid(const Image& grey, const std::vector<int>& factors);

// Central-difference gradients of a grey image -> [h-? , w-?, 2] packed image.
Image compute_gradients(const Image& grey);
// Sobel-style gradients with same-size output (ICA alignment parity).
Image compute_gradients_sobel(const Image& grey);
// Sobel with padding='same' (ICA.py init_ica parity): separate gradx/grady.
void compute_sobel_grad_same(const Image& grey, Image& gradx, Image& grady);

// Circular pad bottom/right (alignment.py init_alignment F.pad circular).
Image circular_pad_br(const Image& img, int pad_bottom, int pad_right);

// Separable Gaussian blur (used for robustness guide + optional smoothing).
Image gaussian_blur(const Image& src, float sigma);

// ---- align.cpp ----------------------------------------------------------
// Per-pyramid-level data precomputed in init_alignment (alignment.py).
struct AlignLevelPrep {
    Image ref_lvl;
    Image gradx;
    Image grady;
    int tile_size = 0;
    int search_radius = 0;
    int ny = 0;
    int nx = 0;
    int patch_P = 0;           // tile_size + 2*search_radius
    int rfft_len = 0;          // patch_P * (patch_P/2+1)
    std::vector<f32> hessian;  // ny*nx*4: h00,h01,h10,h11
    std::vector<cf> ref_rfft;  // ny*nx*rfft_len, precomputed rfft2 of padded ref tiles
};

struct AlignmentPrep {
    std::vector<AlignLevelPrep> levels; // indexed by pyramid level (0=finest)
};

// alignment.py init_alignment: circular-pad ref, pyramid, tiled rfft, ICA prep.
AlignmentPrep init_alignment(const Image& ref_grey, const Config& cfg);

// alignment.py align: multi-scale BM + ICA using precomputed reference data.
FlowField align(const AlignmentPrep& ref_prep, const Image& moving_grey,
                const Config& cfg);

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
                    const Image* accumulated_robustness = nullptr);

// Whole-image convenience wrappers (num/den are full [Hs, Ws, nch]).
void merge_comp(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                const Image& robustness, int tile_size,
                Image& num, Image& den, const Config& cfg);
void merge_ref(const Image& ref_raw, const CovField& covs,
               Image& num, Image& den, const Config& cfg,
               const Image* accumulated_robustness = nullptr);

} // namespace hhsr
