#include "stages.h"
#include "parallel.h"

namespace hhsr {

static inline f32 denoise_power_merge(f32 r_acc, f32 power_max, f32 max_frame_count) {
    return (r_acc <= max_frame_count) ? power_max : 1.f;
}

static inline int denoise_range_merge(f32 r_acc, int rad_max, f32 max_frame_count) {
    return (r_acc <= max_frame_count) ? rad_max : 1;
}

// Bilinear interpolation of covariance field, then inverse.
static inline bool interp_inv_cov(const CovField& covs, f32 kmap_i, f32 kmap_j,
                                  f32& ixx, f32& ixy, f32& iyy) {
    double intpart = 0.0;
    // Python parity: frac from modf, base index from int() truncation.
    f32 frac_x = (f32)std::modf((double)kmap_j, &intpart);
    int fx = std::max((int)kmap_j, 0);
    f32 frac_y = (f32)std::modf((double)kmap_i, &intpart);
    int fy = std::max((int)kmap_i, 0);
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
    if (det == 0.f) return false;
    f32 inv = 1.f / det;
    ixx = inv * yy;
    ixy = -inv * xy;
    iyy = inv * xx;
    return true;
}

// Core accumulation used for both comp and ref (Python merge.py semantics).
static void accumulate(const Image& img, const FlowField* flow, const CovField& covs,
                       const Image* robustness, int tile_size,
                       Image& num, Image& den, int y0, const Config& cfg, f32 ref_rob) {
    int band_h = num.h, Ws = num.w;
    int lr_h = img.h, lr_w = img.w;
    int nch = cfg.bayer_mode ? 3 : 1;
    bool iso = (cfg.kernel == KernelShape::Iso);
    f32 scale = cfg.scale;

    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            f32 lr_x = (hr_j + 0.5f) / scale;
            f32 lr_y = (hr_i + 0.5f) / scale;

            f32 flowx = 0.f, flowy = 0.f;
            if (flow && flow->nx > 0 && flow->ny > 0) {
                int px = std::min((int)(lr_x / std::max(1, tile_size)), flow->nx - 1);
                int py = std::min((int)(lr_y / std::max(1, tile_size)), flow->ny - 1);
                flowx = flow->dx(py, px);
                flowy = flow->dy(py, px);
            }

            f32 local_r = ref_rob;
            if (robustness && robustness->h > 0 && robustness->w > 0) {
                int i_r = std::min((int)lr_y, robustness->h - 1);
                int j_r = std::min((int)lr_x, robustness->w - 1);
                local_r = robustness->at(i_r, j_r);
            }

            f32 lr_mov_x = lr_x + flowx;
            f32 lr_mov_y = lr_y + flowy;
            if (!(lr_mov_x >= 0.f && lr_mov_x < (f32)lr_w && lr_mov_y >= 0.f && lr_mov_y < (f32)lr_h))
                continue;

            f32 ixx = 0.f, ixy = 0.f, iyy = 0.f;
            if (!iso) {
                f32 kmap_j, kmap_i;
                if (cfg.bayer_mode) {
                    kmap_j = lr_mov_x / 2.f - 0.5f;
                    kmap_i = lr_mov_y / 2.f - 0.5f;
                } else {
                    kmap_j = lr_mov_x - 0.5f;
                    kmap_i = lr_mov_y - 0.5f;
                }
                if (!interp_inv_cov(covs, kmap_i, kmap_j, ixx, ixy, iyy)) continue;
            }

            int center_j = (int)lr_mov_x;
            int center_i = (int)lr_mov_y;
            f32 lr_mov_j = lr_mov_x - 0.5f;
            f32 lr_mov_i = lr_mov_y - 0.5f;

            f32 val[3] = {0.f, 0.f, 0.f};
            f32 acc[3] = {0.f, 0.f, 0.f};
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int j = center_j + dj, i = center_i + di;
                    if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;

                    int channel = cfg.bayer_mode ? cfg.cfa.p[i & 1][j & 1] : 0;
                    f32 c = img.at(i, j);
                    f32 dist_x = (f32)j - lr_mov_j, dist_y = (f32)i - lr_mov_i;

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

// Python merge.py accumulate_ref path (Alg. 11), including optional
// accumulated_robustness_denoiser.merge behavior.
static void accumulate_ref(const Image& ref_raw, const CovField& covs,
                           Image& num, Image& den, int y0, const Config& cfg,
                           const Image* accumulated_robustness) {
    int band_h = num.h, Ws = num.w;
    int lr_h = ref_raw.h, lr_w = ref_raw.w;
    int nch = cfg.bayer_mode ? 3 : 1;
    bool iso = (cfg.kernel == KernelShape::Iso);
    f32 scale = cfg.scale;
    bool robustness_denoise = cfg.accumulated_robustness_enabled &&
                              accumulated_robustness &&
                              accumulated_robustness->h > 0 &&
                              accumulated_robustness->w > 0;

    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            // Python merge_ref uses output/scale (no +0.5).
            f32 coarse_y = (f32)hr_i / scale;
            f32 coarse_x = (f32)hr_j / scale;

            f32 ixx = 0.f, ixy = 0.f, iyy = 0.f;
            if (!iso) {
                f32 kmap_j, kmap_i;
                if (cfg.bayer_mode) {
                    kmap_j = (coarse_x - 0.5f) / 2.f;
                    kmap_i = (coarse_y - 0.5f) / 2.f;
                } else {
                    kmap_j = coarse_x;
                    kmap_i = coarse_y;
                }
                if (!interp_inv_cov(covs, kmap_i, kmap_j, ixx, ixy, iyy)) continue;
            }

            f32 additional_denoise_power = 1.f;
            int rad = 1;
            f32 local_acc_r = 0.f;
            if (robustness_denoise) {
                int rr = std::min((int)std::lround(coarse_y), accumulated_robustness->h - 1);
                int rc = std::min((int)std::lround(coarse_x), accumulated_robustness->w - 1);
                local_acc_r = accumulated_robustness->at(rr, rc);
                additional_denoise_power = denoise_power_merge(
                    local_acc_r,
                    cfg.accumulated_robustness_max_multiplier,
                    cfg.accumulated_robustness_max_frame_count);
                rad = denoise_range_merge(
                    local_acc_r,
                    cfg.accumulated_robustness_rad_max,
                    cfg.accumulated_robustness_max_frame_count);
            }

            int center_j = (int)std::lround(coarse_x);
            int center_i = (int)std::lround(coarse_y);
            f32 val[3] = {0.f, 0.f, 0.f};
            f32 acc[3] = {0.f, 0.f, 0.f};
            for (int di = -rad; di <= rad; ++di) {
                for (int dj = -rad; dj <= rad; ++dj) {
                    int j = center_j + dj, i = center_i + di;
                    if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;
                    int channel = cfg.bayer_mode ? cfg.cfa.p[i & 1][j & 1] : 0;
                    f32 c = ref_raw.at(i, j);
                    f32 dist_x = (f32)j - coarse_x;
                    f32 dist_y = (f32)i - coarse_y;

                    f32 yv;
                    if (iso) yv = std::max(0.f, 2.f * (dist_x * dist_x + dist_y * dist_y));
                    else     yv = std::max(0.f, ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y);
                    yv /= additional_denoise_power;
                    f32 w = std::exp(-0.5f * yv);

                    val[channel] += c * w;
                    acc[channel] += w;
                }
            }

            if (robustness_denoise && local_acc_r < cfg.accumulated_robustness_max_frame_count) {
                // Python overwrite path to enforce single-frame-like behavior.
                for (int ch = 0; ch < nch; ++ch) {
                    num.at(local_i, hr_j, ch) = val[ch];
                    den.at(local_i, hr_j, ch) = acc[ch];
                }
            } else {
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
                    const Image* accumulated_robustness) {
    accumulate_ref(ref_raw, covs, num_band, den_band, y0, cfg, accumulated_robustness);
}

void merge_comp(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                const Image& robustness, int tile_size,
                Image& num, Image& den, const Config& cfg) {
    merge_comp_band(comp_raw, flow, covs, robustness, tile_size, num, den, 0, cfg);
}

void merge_ref(const Image& ref_raw, const CovField& covs,
               Image& num, Image& den, const Config& cfg,
               const Image* accumulated_robustness) {
    merge_ref_band(ref_raw, covs, num, den, 0, cfg, accumulated_robustness);
}

} // namespace hhsr
