#include "stages.h"
#include "parallel.h"

namespace hhsr {

namespace {

// Python utils_image dogson_quadratic_kernel equivalent.
static inline f32 dogson_w(f32 d) {
    f32 ax = std::fabs(d);
    if (ax <= 0.5f) return -2.f * ax * ax + 1.f;
    if (ax <= 1.5f) return ax * ax - 2.5f * ax + 1.5f;
    return 0.f;
}

// Alg. 7: guide image at half resolution, undoing white balance.
static Image compute_guide(const Image& raw, const Config& cfg) {
    if (!cfg.bayer_mode) {
        Image g(raw.h, raw.w, 1);
        g.data = raw.data;
        return g;
    }
    int gh = raw.h / 2, gw = raw.w / 2;
    Image guide(gh, gw, 3);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 gsum = 0.f;
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    uint8_t c = cfg.cfa.p[i][j];
                    f32 v = raw.at(2 * y + i, 2 * x + j) / cfg.white_balance[c];
                    if (c == 1) gsum += v;
                    else        guide.at(y, x, c) = v;
                }
            }
            guide.at(y, x, 1) = 0.5f * gsum;
        }
    }
    return guide;
}

// Alg. 8: 3x3 local mean and variance.
static void local_stats_3x3(const Image& guide, Image& means, Image& vars) {
    means = Image(guide.h, guide.w, guide.c);
    vars  = Image(guide.h, guide.w, guide.c);
    for (int ch = 0; ch < guide.c; ++ch) {
        for (int y = 0; y < guide.h; ++y) {
            for (int x = 0; x < guide.w; ++x) {
                f32 s = 0.f, s2 = 0.f;
                for (int i = -1; i <= 1; ++i) {
                    int yy = (int)clampf((f32)(y + i), 0.f, (f32)(guide.h - 1));
                    for (int j = -1; j <= 1; ++j) {
                        int xx = (int)clampf((f32)(x + j), 0.f, (f32)(guide.w - 1));
                        f32 v = guide.at(yy, xx, ch);
                        s += v;
                        s2 += v * v;
                    }
                }
                f32 m = s / 9.f;
                means.at(y, x, ch) = m;
                vars.at(y, x, ch) = s2 / 9.f - m * m;
            }
        }
    }
}

// Python robustness.upscale_warp_stats (Dogson interpolation).
static Image upscale_warp_stats(const Image& lr, int tile_size, const FlowField* flow) {
    int nc = lr.c;
    bool bayer_mode = (nc == 3);
    int up = bayer_mode ? 2 : 1;
    int hr_h = bayer_mode ? lr.h * 2 : lr.h;
    int hr_w = bayer_mode ? lr.w * 2 : lr.w;
    Image hr(hr_h, hr_w, nc);

    parallel_rows(hr_h, 0, [&](int y) {
        for (int x = 0; x < hr_w; ++x) {
            f32 flow_x = 0.f, flow_y = 0.f;
            if (flow && flow->nx > 0 && flow->ny > 0) {
                int py = std::min((int)(y / std::max(1, tile_size)), flow->ny - 1);
                int px = std::min((int)(x / std::max(1, tile_size)), flow->nx - 1);
                flow_x = flow->dx(py, px);
                flow_y = flow->dy(py, px);
            }

            f32 lr_y = (y + flow_y + 0.5f) / (f32)up - 0.5f;
            f32 lr_x = (x + flow_x + 0.5f) / (f32)up - 0.5f;
            if (!(lr_y >= 0.f && lr_y < (f32)lr.h && lr_x >= 0.f && lr_x < (f32)lr.w)) {
                for (int c = 0; c < nc; ++c) hr.at(y, x, c) = INFINITY;
                continue;
            }

            int cy = (int)std::lround(lr_y);
            int cx = (int)std::lround(lr_x);
            f32 acc[3] = {0.f, 0.f, 0.f};
            f32 wacc = 0.f;
            for (int i = -1; i <= 1; ++i) {
                int yy = (int)clampf((f32)(cy + i), 0.f, (f32)(lr.h - 1));
                f32 wy = dogson_w((f32)yy - lr_y);
                for (int j = -1; j <= 1; ++j) {
                    int xx = (int)clampf((f32)(cx + j), 0.f, (f32)(lr.w - 1));
                    f32 w = wy * dogson_w((f32)xx - lr_x);
                    for (int c = 0; c < nc; ++c) acc[c] += lr.at(yy, xx, c) * w;
                    wacc += w;
                }
            }
            for (int c = 0; c < nc; ++c) hr.at(y, x, c) = acc[c] / std::max(wacc, 1e-8f);
        }
    });
    return hr;
}

} // namespace

RefStats init_robustness(const Image& ref_raw, const Config& cfg) {
    RefStats st;
    if (!cfg.robustness_enabled) return st;
    Image guide = compute_guide(ref_raw, cfg);
    Image means_lr, vars_lr;
    local_stats_3x3(guide, means_lr, vars_lr);
    st.means = upscale_warp_stats(means_lr, 0, nullptr);
    st.stds  = upscale_warp_stats(vars_lr, 0, nullptr);
    return st;
}

Image compute_robustness(const Image& comp_raw, const RefStats& ref_stats,
                         const FlowField& flow, int tile_size, const Config& cfg) {
    const int rh = comp_raw.h, rw = comp_raw.w;
    if (!cfg.robustness_enabled) {
        Image r(rh, rw, 1);
        std::fill(r.data.begin(), r.data.end(), 1.f);
        return r;
    }

    Image guide = compute_guide(comp_raw, cfg);
    Image cmeans_lr, cvars_lr;
    local_stats_3x3(guide, cmeans_lr, cvars_lr);
    (void)cvars_lr;
    Image cmeans = upscale_warp_stats(cmeans_lr, tile_size, &flow);

    int nc = ref_stats.means.c;
    int tny = flow.ny, tnx = flow.nx;

    // Python compute_s.
    std::vector<f32> S((size_t)tny * tnx, cfg.r_s2);
    for (int py = 0; py < tny; ++py) {
        for (int px = 0; px < tnx; ++px) {
            f32 mnx = 1e30f, mny = 1e30f, mxx = -1e30f, mxy = -1e30f;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int yy = py + i, xx = px + j;
                    if (yy < 0 || yy >= tny || xx < 0 || xx >= tnx) continue;
                    f32 fx = flow.dx(yy, xx), fy = flow.dy(yy, xx);
                    mnx = std::min(mnx, fx); mxx = std::max(mxx, fx);
                    mny = std::min(mny, fy); mxy = std::max(mxy, fy);
                }
            }
            f32 d0 = mxx - mnx, d1 = mxy - mny;
            S[(size_t)py * tnx + px] = (d0 * d0 + d1 * d1 > cfg.r_Mt * cfg.r_Mt) ? cfg.r_s1 : cfg.r_s2;
        }
    }

    Image R(rh, rw, 1);
    parallel_rows(rh, cfg.num_threads, [&](int y) {
        int py = std::min((int)(y / std::max(1, tile_size)), std::max(0, tny - 1));
        for (int x = 0; x < rw; ++x) {
            int px = std::min((int)(x / std::max(1, tile_size)), std::max(0, tnx - 1));
            f32 d_sq = 0.f, sigma_sq = 0.f;
            for (int c = 0; c < nc; ++c) {
                f32 rm = ref_stats.means.at(y, x, c);
                f32 rs = ref_stats.stds.at(y, x, c);
                f32 cm = cmeans.at(y, x, c);
                f32 dp = std::fabs(rm - cm);

                f32 brightness = clampf(rm, 0.f, 1.f);
                f32 sigma_t_sq, d_t_sq;
                if (cfg.noise_curves_ready && cfg.noise_std_curve.size() > 1 &&
                    cfg.noise_diff_curve.size() == cfg.noise_std_curve.size()) {
                    int id_noise = (int)std::lround(1000.f * brightness);
                    f32 sigma_t = cfg.noise_std_curve[(size_t)id_noise];
                    f32 d_t = cfg.noise_diff_curve[(size_t)id_noise];
                    sigma_t_sq = sigma_t * sigma_t;
                    d_t_sq = d_t * d_t;
                } else {
                    sigma_t_sq = std::max(cfg.alpha * brightness + cfg.beta, 1e-8f);
                    d_t_sq = sigma_t_sq;
                }

                sigma_sq += std::max(rs, sigma_t_sq);
                f32 dp_sq = dp * dp;
                f32 shrink = dp_sq / (dp_sq + d_t_sq);
                d_sq += dp_sq * shrink * shrink;
            }

            f32 s = S[(size_t)py * tnx + px];
            // Numba's clamp = min(max(x,0),1) maps NaN -> 0 (fmax(NaN,0)=0).
            // This is relied on when the warped comp mean is +inf at an
            // out-of-bounds warp: d_sq becomes NaN and Python yields R=0
            // ("infinity will imply R = 0"). Using comparison-based clampf here
            // would instead return NaN and leak into the merge as edge
            // specks/dots, so replicate the fmin/fmax behaviour exactly.
            f32 val = s * std::exp(-d_sq / std::max(sigma_sq, 1e-8f)) - cfg.r_t;
            R.at(y, x) = std::fmin(std::fmax(val, 0.f), 1.f);
        }
    });

    // Python local_min (5x5).
    Image r(rh, rw, 1);
    parallel_rows(rh, cfg.num_threads, [&](int y) {
        for (int x = 0; x < rw; ++x) {
            f32 mn = 1e30f;
            for (int i = -2; i <= 2; ++i) {
                int yy = (int)clampf((f32)(y + i), 0.f, (f32)(rh - 1));
                for (int j = -2; j <= 2; ++j) {
                    int xx = (int)clampf((f32)(x + j), 0.f, (f32)(rw - 1));
                    mn = std::min(mn, R.at(yy, xx));
                }
            }
            r.at(y, x) = mn;
        }
    });
    return r;
}

} // namespace hhsr
