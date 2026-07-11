#include "stages.h"
#include "parallel.h"

namespace hhsr {

static inline int alignment_raw_scale(const Config& cfg) {
    return (cfg.bayer_mode && !cfg.alignment_full_res) ? 2 : 1;
}

// Bilinearly interpolate the 2x2 covariance field at (kmap_i, kmap_j) and
// return its inverse [ixx, ixy, iyy]. Returns false if degenerate.
static inline bool interp_inv_cov(const CovField& covs, f32 kmap_i, f32 kmap_j,
                                  f32& ixx, f32& ixy, f32& iyy) {
    f32 frac_x = kmap_j - (f32)((int)kmap_j);
    f32 frac_y = kmap_i - (f32)((int)kmap_i);
    int fx = std::max((int)kmap_j, 0), fy = std::max((int)kmap_i, 0);
    int cx = std::min(fx + 1, covs.w - 1), cy = std::min(fy + 1, covs.h - 1);

    const f32* tl = covs.at(fy, fx);
    const f32* tr = covs.at(fy, cx);
    const f32* bl = covs.at(cy, fx);
    const f32* br = covs.at(cy, cx);

    auto lerp2 = [&](int idx) {
        f32 top = tl[idx] + frac_x * (tr[idx] - tl[idx]);
        f32 bot = bl[idx] + frac_x * (br[idx] - bl[idx]);
        return top + frac_y * (bot - top);
    };
    f32 xx = lerp2(0), xy = lerp2(1), yy = lerp2(3);
    f32 det = xx * yy - xy * xy;
    if (std::fabs(det) <= 1e-10f) {
        ixx = 1.f; ixy = 0.f; iyy = 1.f;
        return true;
    }
    f32 inv = 1.f / det;
    ixx =  inv * yy; ixy = -inv * xy; iyy = inv * xx;
    return true;
}

// Core accumulation shared by comp and ref frames (Alg. 4 / Alg. 11).
// num_band/den_band cover global output rows [y0, y0 + band.h).
static void accumulate(const Image& img, const FlowField* flow, const CovField& covs,
                       const Image* robustness, int tile_size,
                       Image& num, Image& den, int y0, const Config& cfg, f32 ref_rob) {
    int band_h = num.h, Ws = num.w;
    int lr_h = img.h, lr_w = img.w;
    int nch = cfg.bayer_mode ? 3 : 1;
    bool iso = (cfg.kernel == KernelShape::Iso);
    f32 scale = cfg.scale;
    int up = alignment_raw_scale(cfg);

    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            f32 lr_x = (hr_j + 0.5f) / scale;
            f32 lr_y = (hr_i + 0.5f) / scale;

            f32 flowx = 0.f, flowy = 0.f;
            if (flow) {
                // Index the flow tile in the alignment guide coordinates.
                int px = std::min((int)((lr_x / up) / tile_size), flow->nx - 1);
                int py = std::min((int)((lr_y / up) / tile_size), flow->ny - 1);
                flowx = flow->dx(py, px) * up;
                flowy = flow->dy(py, px) * up;
            }

            f32 local_r = ref_rob;
            if (robustness) {
                int i_r = std::min((int)lr_y, robustness->h - 1);
                int j_r = std::min((int)lr_x, robustness->w - 1);
                local_r = robustness->at(i_r, j_r);
            }

            f32 lr_mov_x = lr_x + flowx;
            f32 lr_mov_y = lr_y + flowy;
            if (!(lr_mov_x >= 0 && lr_mov_x < lr_w && lr_mov_y >= 0 && lr_mov_y < lr_h))
                continue;

            f32 ixx = 0, ixy = 0, iyy = 0;
            if (!iso) {
                f32 kmap_j, kmap_i;
                if (cfg.bayer_mode) { kmap_j = lr_mov_x / 2 - 0.5f; kmap_i = lr_mov_y / 2 - 0.5f; }
                else                { kmap_j = lr_mov_x - 0.5f;     kmap_i = lr_mov_y - 0.5f; }
                if (!interp_inv_cov(covs, kmap_i, kmap_j, ixx, ixy, iyy)) continue;
            }

            int center_j = (int)lr_mov_x, center_i = (int)lr_mov_y;
            f32 lr_mov_j = lr_mov_x - 0.5f, lr_mov_i = lr_mov_y - 0.5f;

            f32 val[3] = {0, 0, 0}, acc[3] = {0, 0, 0};
            int rad = std::max(1, cfg.merge_radius);
            for (int di = -rad; di <= rad; ++di) {
                for (int dj = -rad; dj <= rad; ++dj) {
                    int j = center_j + dj, i = center_i + di;
                    if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;

                    int channel = cfg.bayer_mode ? cfg.cfa.p[i & 1][j & 1] : 0;
                    f32 c = img.at(i, j);

                    f32 dist_x = j - lr_mov_j, dist_y = i - lr_mov_i;
                    f32 z;
                    if (iso) z = 2.f * (dist_x * dist_x + dist_y * dist_y);
                    else     z = ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
                    z = std::max(0.f, z);
                    f32 w = std::exp(-0.5f * z);

                    val[channel] += w * local_r * c;
                    acc[channel] += w * local_r;
                }
            }
            for (int ch = 0; ch < nch; ++ch) {
                num.at(local_i, hr_j, ch) += val[ch];
                den.at(local_i, hr_j, ch) += acc[ch];
            }
        }
    });
}

// Matches Python's denoise_power_merge from utils_image.py
static inline f32 denoise_power_merge(f32 r_acc, f32 power_max, f32 max_frame_count) {
    if (r_acc <= max_frame_count) {
        return power_max;
    } else {
        return 1.f;
    }
}

// Matches Python's denoise_range_merge from utils_image.py
static inline f32 denoise_range_merge(f32 r_acc, f32 rad_max, f32 max_frame_count) {
    f32 rad_min = 1.f; // 3x3 window
    if (r_acc <= max_frame_count) {
        return rad_max;
    } else {
        return rad_min;
    }
}

static void accumulate_ref(const Image& img, const CovField& covs,
                           Image& num, Image& den, int y0, const Config& cfg,
                           const Image* acc_robustness = nullptr) {
    int band_h = num.h, Ws = num.w;
    int lr_h = img.h, lr_w = img.w;
    int nch = cfg.bayer_mode ? 3 : 1;
    bool iso = (cfg.kernel == KernelShape::Iso);
    f32 scale = cfg.scale;

    // Accumulated robustness denoiser parameters (matches Python's merge.py)
    bool robustness_denoise = (acc_robustness != nullptr);
    f32 rad_max = cfg.merge_radius;
    f32 max_multiplier = 1.f;
    f32 max_frame_count = cfg.max_frame_count;

    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            f32 lr_x = (f32)hr_j / scale;
            f32 lr_y = (f32)hr_i / scale;

            f32 ixx = 0, ixy = 0, iyy = 0;
            if (!iso) {
                f32 kmap_j, kmap_i;
                if (cfg.bayer_mode) { kmap_j = (lr_x - 0.5f) / 2.f; kmap_i = (lr_y - 0.5f) / 2.f; }
                else                { kmap_j = lr_x;                kmap_i = lr_y; }
                if (!interp_inv_cov(covs, kmap_i, kmap_j, ixx, ixy, iyy)) continue;
            }

            // Fetch accumulated robustness if available (matches Python's merge.py)
            f32 local_acc_r = 0.f;
            f32 additional_denoise_power = 1.f;
            f32 rad = std::max(1.f, (f32)cfg.merge_radius);
            
            if (robustness_denoise) {
                int iy = std::min((int)std::round(lr_y), acc_robustness->h - 1);
                int ix = std::min((int)std::round(lr_x), acc_robustness->w - 1);
                local_acc_r = acc_robustness->at(iy, ix);
                additional_denoise_power = denoise_power_merge(local_acc_r, max_multiplier, max_frame_count);
                rad = denoise_range_merge(local_acc_r, rad_max, max_frame_count);
            }

            int center_j = (int)std::lround(lr_x);
            int center_i = (int)std::lround(lr_y);

            f32 val[3] = {0, 0, 0}, acc[3] = {0, 0, 0};
            for (int di = -(int)rad; di <= (int)rad; ++di) {
                for (int dj = -(int)rad; dj <= (int)rad; ++dj) {
                    int j = center_j + dj, i = center_i + di;
                    if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;

                    int channel = cfg.bayer_mode ? cfg.cfa.p[i & 1][j & 1] : 0;
                    f32 c = img.at(i, j);

                    f32 dist_x = j - lr_x, dist_y = i - lr_y;
                    f32 z;
                    if (iso) z = 2.f * (dist_x * dist_x + dist_y * dist_y);
                    else     z = ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
                    z = std::max(0.f, z);
                    
                    // Apply additional_denoise_power (matches Python's merge.py line 215)
                    z /= additional_denoise_power;
                    
                    f32 w = std::exp(-0.5f * z);

                    val[channel] += w * c;
                    acc[channel] += w;
                }
            }

            // Reference overwrite logic (matches Python's merge.py lines 223-233)
            if (robustness_denoise && local_acc_r < max_frame_count) {
                // Overwrite values to enforce single frame demosaicing
                for (int ch = 0; ch < nch; ++ch) {
                    num.at(local_i, hr_j, ch) = val[ch];
                    den.at(local_i, hr_j, ch) = acc[ch];
                }
            } else {
                // Normal accumulation
                for (int ch = 0; ch < nch; ++ch) {
                    num.at(local_i, hr_j, ch) += val[ch];
                    den.at(local_i, hr_j, ch) += acc[ch];
                }
            }
        }
    });
}

void merge_comp_band(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                     const Image& robustness, int tile_size,
                     Image& num_band, Image& den_band, int y0, const Config& cfg) {
    accumulate(comp_raw, &flow, covs, &robustness, tile_size, num_band, den_band, y0, cfg, 1.f);
}

void merge_ref_band(const Image& ref_raw, const CovField& covs,
                    Image& num_band, Image& den_band, int y0, const Config& cfg,
                    const Image* acc_robustness) {
    accumulate_ref(ref_raw, covs, num_band, den_band, y0, cfg, acc_robustness);
}

void merge_comp(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                const Image& robustness, int tile_size,
                Image& num, Image& den, const Config& cfg) {
    merge_comp_band(comp_raw, flow, covs, robustness, tile_size, num, den, 0, cfg);
}

void merge_ref(const Image& ref_raw, const CovField& covs,
               Image& num, Image& den, const Config& cfg,
               const Image* acc_robustness) {
    merge_ref_band(ref_raw, covs, num, den, 0, cfg, acc_robustness);
}

} // namespace hhsr
