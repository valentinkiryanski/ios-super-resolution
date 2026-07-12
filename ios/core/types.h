#pragma once
//
// Core data types for the Handheld Multi-Frame Super-Resolution port.
//
// This is a faithful C++ CPU re-implementation of the algorithm from
// Wronski et al. (SIGGRAPH 2019), ported from the Python/Numba reference in
// this repository. The types are intentionally simple (flat row-major float
// buffers) so the same data can later be uploaded to a GPU (Vulkan SSBOs)
// without changing the algorithm code.
//
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

namespace hhsr {

using f32 = float;

// Row-major image / tensor with an arbitrary number of interleaved channels.
struct Image {
    int h = 0;
    int w = 0;
    int c = 1;
    std::vector<f32> data;

    Image() = default;
    Image(int h_, int w_, int c_ = 1) : h(h_), w(w_), c(c_), data((size_t)h_ * w_ * c_, 0.f) {}

    inline f32&       at(int y, int x, int ch = 0)       { return data[((size_t)y * w + x) * c + ch]; }
    inline const f32& at(int y, int x, int ch = 0) const { return data[((size_t)y * w + x) * c + ch]; }

    inline bool inside(int y, int x) const { return y >= 0 && y < h && x >= 0 && x < w; }
    inline size_t size() const { return data.size(); }
};

// Per-tile optical flow field: shape [nTilesY, nTilesX, 2] (dx, dy).
struct FlowField {
    int ny = 0;
    int nx = 0;
    std::vector<f32> flow; // ny*nx*2

    FlowField() = default;
    FlowField(int ny_, int nx_) : ny(ny_), nx(nx_), flow((size_t)ny_ * nx_ * 2, 0.f) {}

    inline f32& dx(int ty, int tx) { return flow[((size_t)ty * nx + tx) * 2 + 0]; }
    inline f32& dy(int ty, int tx) { return flow[((size_t)ty * nx + tx) * 2 + 1]; }
    inline f32 dx(int ty, int tx) const { return flow[((size_t)ty * nx + tx) * 2 + 0]; }
    inline f32 dy(int ty, int tx) const { return flow[((size_t)ty * nx + tx) * 2 + 1]; }
};

// Per-tile symmetric 2x2 Hessian accumulated from Sobel gradients.
struct TileHessian {
    int ny = 0;
    int nx = 0;
    std::vector<f32> a00, a01, a11;

    TileHessian() = default;
    TileHessian(int ny_, int nx_)
        : ny(ny_), nx(nx_),
          a00((size_t)ny_ * nx_, 0.f),
          a01((size_t)ny_ * nx_, 0.f),
          a11((size_t)ny_ * nx_, 0.f) {}

    inline f32& v00(int ty, int tx) { return a00[(size_t)ty * nx + tx]; }
    inline f32& v01(int ty, int tx) { return a01[(size_t)ty * nx + tx]; }
    inline f32& v11(int ty, int tx) { return a11[(size_t)ty * nx + tx]; }
    inline f32 v00(int ty, int tx) const { return a00[(size_t)ty * nx + tx]; }
    inline f32 v01(int ty, int tx) const { return a01[(size_t)ty * nx + tx]; }
    inline f32 v11(int ty, int tx) const { return a11[(size_t)ty * nx + tx]; }
};

// Per-grey-pixel 2x2 covariance field (steerable kernels): [h, w, 4] = xx,xy,yx,yy.
struct CovField {
    int h = 0;
    int w = 0;
    std::vector<f32> cov;

    CovField() = default;
    CovField(int h_, int w_) : h(h_), w(w_), cov((size_t)h_ * w_ * 4, 0.f) {}

    inline f32* at(int y, int x) { return &cov[((size_t)y * w + x) * 4]; }
    inline const f32* at(int y, int x) const { return &cov[((size_t)y * w + x) * 4]; }
};

enum class GreyMethod { Decimate }; // FFT-grey omitted on CPU; decimate is used throughout.
enum class KernelShape { Iso, Steerable };
enum class SelectionLaw { HardThreshold, Linear };

// 2x2 Bayer CFA pattern (indices into {R=0,G=1,B=2}).
struct CFA {
    uint8_t p[2][2] = {{0, 1}, {1, 2}}; // default RGGB
};

// Full pipeline configuration, mirroring configs/default.yaml.
struct Config {
    float scale = 2.0f;
    int   input_crop_factor = 1; // 2 = center-crop half-res before SR (3 MP -> 12 MP out).
    bool  bayer_mode = true;

    // Noise model: sigma^2 = alpha * I + beta   (already scaled for ISO).
    float alpha = 1.80710882e-4f;
    float beta  = 3.1937599182e-6f;
    // Monte-Carlo std/diff curves (fast_monte_carlo.py), indexed by round(1000*brightness).
    std::vector<f32> noise_std_curve;
    std::vector<f32> noise_diff_curve;
    bool noise_curves_ready = false;

    // Alignment grey: Python uses FFT lowpass (desktop). Full-res FFT needs ~200 MB
    // scratch on 12 MP and jetsams iPhone — default to separable binomial lowpass.
    // FFT lowpass for alignment grey. Safe by default: applied at half-res
    // (decimated), so spectrum is only ~24 MB for a 12 MP image.
    bool align_fft_grey = true;
    std::vector<int> bm_factors      = {1, 2, 4, 4};
    std::vector<int> bm_tile_sizes   = {16, 16, 16, 8};
    std::vector<int> bm_search_radii = {1, 4, 4, 4};
    // Indexed coarse-to-fine (matches alignment.py zip order).
    std::vector<std::string> bm_metrics = {"L1", "L2", "L2", "L2"};
    int  ica_n_iter = 3;

    // Robustness.
    bool  robustness_enabled = true;
    float r_t  = 0.12f;
    float r_s1 = 2.0f;
    float r_s2 = 12.0f;
    float r_Mt = 0.8f;

    // Merge / steerable kernels.
    KernelShape  kernel = KernelShape::Steerable;
    SelectionLaw selection = SelectionLaw::Linear;
    bool  snr_auto_tune = true;
    float k_detail  = 0.25f;
    float k_denoise = 3.5f;
    float D_th      = 0.005f;
    float D_tr      = 0.014f;
    float k_stretch = 4.0f;
    float k_shrink  = 2.0f;
    float color_saturation = 1.0f;

    // accumulated_robustness_denoiser (merge.py accumulate_ref) — disabled by default.
    bool  acc_rob_enabled = false;
    int   acc_rob_rad_max = 2;
    float acc_rob_max_multiplier = 8.f;
    int   acc_rob_max_frame_count = 2;

    CFA cfa;
    float white_balance[3] = {1.f, 1.f, 1.f};

    int   orientation = 1;
    bool  has_color_matrix = false;
    float color_matrix[9] = {1,0,0, 0,1,0, 0,0,1};
    bool  has_cam_to_srgb = false;
    float cam_to_srgb[9] = {1,0,0, 0,1,0, 0,0,1};
    bool  bake_srgb = false;

    std::string camera_make;
    std::string camera_model;

    int num_threads = 0;      // 0 => hardware_concurrency
    bool use_metal = false;   // Metal compute backend (falls back to CPU when false)
};

inline f32 clampf(f32 v, f32 lo, f32 hi) { return v < lo ? lo : (v > hi ? hi : v); }

} // namespace hhsr
