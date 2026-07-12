#include "stages.h"
#include "parallel.h"

namespace hhsr {

// Bilinear flow sampling on the tile grid with motion-edge protection.
// If neighboring tile motions disagree strongly, fall back to nearest tile
// to avoid blending across moving subject boundaries. Also returns a
// consistency score in [0,1] used to downweight uncertain motion regions.
static inline void sample_flow_edge_aware(const FlowField& flow, f32 gy, f32 gx,
                                          f32 edge_thresh, f32& out_dx, f32& out_dy,
                                          f32& consistency) {
    if (flow.nx <= 0 || flow.ny <= 0) {
        out_dx = 0.f;
        out_dy = 0.f;
        consistency = 0.f;
        return;
    }

    gx = clampf(gx, 0.f, (f32)(flow.nx - 1));
    gy = clampf(gy, 0.f, (f32)(flow.ny - 1));

    int x0 = (int)std::floor(gx), y0 = (int)std::floor(gy);
    int x1 = std::min(x0 + 1, flow.nx - 1), y1 = std::min(y0 + 1, flow.ny - 1);
    f32 fx = gx - x0, fy = gy - y0;

    f32 dx00 = flow.dx(y0, x0), dy00 = flow.dy(y0, x0);
    f32 dx10 = flow.dx(y0, x1), dy10 = flow.dy(y0, x1);
    f32 dx01 = flow.dx(y1, x0), dy01 = flow.dy(y1, x0);
    f32 dx11 = flow.dx(y1, x1), dy11 = flow.dy(y1, x1);

    auto diff2 = [](f32 ax, f32 ay, f32 bx, f32 by) {
        f32 dx = ax - bx, dy = ay - by;
        return dx * dx + dy * dy;
    };

    f32 max_diff2 = 0.f;
    max_diff2 = std::max(max_diff2, diff2(dx00, dy00, dx10, dy10));
    max_diff2 = std::max(max_diff2, diff2(dx00, dy00, dx01, dy01));
    max_diff2 = std::max(max_diff2, diff2(dx00, dy00, dx11, dy11));
    max_diff2 = std::max(max_diff2, diff2(dx10, dy10, dx01, dy01));
    max_diff2 = std::max(max_diff2, diff2(dx10, dy10, dx11, dy11));
    max_diff2 = std::max(max_diff2, diff2(dx01, dy01, dx11, dy11));

    f32 max_diff = std::sqrt(max_diff2);
    consistency = clampf(edge_thresh / std::max(max_diff, edge_thresh), 0.f, 1.f);

    if (max_diff2 > edge_thresh * edge_thresh) {
        int xn = (int)std::lround(gx);
        int yn = (int)std::lround(gy);
        xn = std::max(0, std::min(xn, flow.nx - 1));
        yn = std::max(0, std::min(yn, flow.ny - 1));
        out_dx = flow.dx(yn, xn);
        out_dy = flow.dy(yn, xn);
        return;
    }

    f32 w00 = (1.f - fx) * (1.f - fy);
    f32 w10 = fx * (1.f - fy);
    f32 w01 = (1.f - fx) * fy;
    f32 w11 = fx * fy;
    out_dx = w00 * dx00 + w10 * dx10 + w01 * dx01 + w11 * dx11;
    out_dy = w00 * dy00 + w10 * dy10 + w01 * dy01 + w11 * dy11;
}

static inline f32 sample_scalar_bilinear(const Image& img, f32 y, f32 x) {
    if (img.w <= 0 || img.h <= 0) return 0.f;
    y = clampf(y, 0.f, (f32)(img.h - 1));
    x = clampf(x, 0.f, (f32)(img.w - 1));
    int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
    int y1 = std::min(y0 + 1, img.h - 1), x1 = std::min(x0 + 1, img.w - 1);
    f32 fy = y - y0, fx = x - x0;
    f32 top = img.at(y0, x0) * (1.f - fx) + img.at(y0, x1) * fx;
    f32 bot = img.at(y1, x0) * (1.f - fx) + img.at(y1, x1) * fx;
    return top * (1.f - fy) + bot * fy;
}

// Bilinearly interpolate the 2x2 covariance field at (kmap_i, kmap_j) and
// return its inverse [ixx, ixy, iyy]. Returns false if degenerate.
static inline bool interp_inv_cov(const CovField& covs, f32 kmap_i, f32 kmap_j,
                                  f32& ixx, f32& ixy, f32& iyy) {
    f32 frac_x = kmap_j - std::floor(kmap_j);
    f32 frac_y = kmap_i - std::floor(kmap_i);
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
    if (det == 0.f) return false;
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
    // Flow coordinates are in alignment-grey pixels. For Bayer we can align
    // either on half-res (flow_up=2 raw px/flow px) or full-res (flow_up=1).
    const int flow_up = (cfg.bayer_mode && cfg.align_full_res) ? 1 : (cfg.bayer_mode ? 2 : 1);

    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            f32 lr_x = (hr_j + 0.5f) / scale;
            f32 lr_y = (hr_i + 0.5f) / scale;

            f32 flowx = 0.f, flowy = 0.f;
            f32 flow_consistency = 1.f;
            if (flow) {
                // Sample flow in tile coordinates (grey space). Blend only when
                // neighboring flows are consistent to reduce visible tile seams
                // while preserving hard motion boundaries.
                f32 gx = (lr_x / flow_up) / tile_size;
                f32 gy = (lr_y / flow_up) / tile_size;
                f32 fdx = 0.f, fdy = 0.f;
                sample_flow_edge_aware(*flow, gy, gx, cfg.r_Mt, fdx, fdy, flow_consistency);
                // Grey-pixel displacement -> raw-pixel displacement.
                flowx = fdx * flow_up;
                flowy = fdy * flow_up;
            }

            f32 local_r = ref_rob;
            if (robustness) {
                // Robustness can be stored at grey (raw/2) or raw resolution.
                int rob_up = 1;
                if (robustness->h > 0 && robustness->w > 0) {
                    rob_up = std::max(1, lr_h / std::max(1, robustness->h));
                }
                local_r = sample_scalar_bilinear(*robustness, lr_y / rob_up, lr_x / rob_up);
            }
            local_r *= flow_consistency;
            if (local_r <= 1e-4f) continue;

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
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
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

void merge_comp_band(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                     const Image& robustness, int tile_size,
                     Image& num_band, Image& den_band, int y0, const Config& cfg) {
    accumulate(comp_raw, &flow, covs, &robustness, tile_size, num_band, den_band, y0, cfg, 1.f);
}

void merge_ref_band(const Image& ref_raw, const CovField& covs,
                    Image& num_band, Image& den_band, int y0, const Config& cfg) {
    accumulate(ref_raw, nullptr, covs, nullptr, 1, num_band, den_band, y0, cfg, 1.f);
}

void merge_comp(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                const Image& robustness, int tile_size,
                Image& num, Image& den, const Config& cfg) {
    merge_comp_band(comp_raw, flow, covs, robustness, tile_size, num, den, 0, cfg);
}

void merge_ref(const Image& ref_raw, const CovField& covs,
               Image& num, Image& den, const Config& cfg) {
    merge_ref_band(ref_raw, covs, num, den, 0, cfg);
}

} // namespace hhsr
