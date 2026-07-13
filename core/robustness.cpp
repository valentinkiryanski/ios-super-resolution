#include "stages.h"
#include "parallel.h"

namespace hhsr {

namespace {

// Alg. 7: guide image at half resolution. For bayer, average the two greens
// and keep R/B, undoing white balance. For grey mode the input is the guide.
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

// Alg. 8: 3x3 local mean (mu) and variance (sigma^2) per channel.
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
                        s += v; s2 += v * v;
                    }
                }
                f32 m = s / 9.f;
                means.at(y, x, ch) = m;
                vars.at(y, x, ch) = s2 / 9.f - m * m;
            }
        }
    }
}

// Dogson quadratic kernel (utils_image.py) for upscale_warp_stats.
static f32 dogson_w(f32 d) {
    f32 ax = std::fabs(d);
    if (ax <= 0.5f) return -2.f * ax * ax + 1.f;
    if (ax <= 1.5f) return ax * ax - 2.5f * ax + 1.5f;
    return 0.f;
}

// Upscale+warp guide-res stats to raw coords (robustness.py upscale_warp_stats).
static bool dogson_sample_channels(const Image& lr, int raw_y, int raw_x,
                                   f32 flow_x, f32 flow_y, int upscale, int nc,
                                   f32* out) {
    f32 lr_y = (raw_y + flow_y + 0.5f) / (f32)upscale - 0.5f;
    f32 lr_x = (raw_x + flow_x + 0.5f) / (f32)upscale - 0.5f;
    if (lr_y < 0.f || lr_x < 0.f || lr_y >= (f32)lr.h || lr_x >= (f32)lr.w)
        return false;
    int cy = (int)std::lround(lr_y), cx = (int)std::lround(lr_x);
    for (int c = 0; c < nc; ++c) out[c] = 0.f;
    f32 wacc = 0.f;
    for (int i = -1; i <= 1; ++i) {
        int yy = (int)clampf((f32)(cy + i), 0.f, (f32)(lr.h - 1));
        f32 wy = dogson_w((f32)yy - lr_y);
        for (int j = -1; j <= 1; ++j) {
            int xx = (int)clampf((f32)(cx + j), 0.f, (f32)(lr.w - 1));
            f32 w = wy * dogson_w((f32)xx - lr_x);
            for (int c = 0; c < nc; ++c)
                out[c] += w * lr.at(yy, xx, c);
            wacc += w;
        }
    }
    if (wacc < 1e-8f) return false;
    f32 inv = 1.f / wacc;
    for (int c = 0; c < nc; ++c) out[c] *= inv;
    return true;
}

} // namespace

RefStats init_robustness(const Image& ref_raw, const Config& cfg) {
    RefStats st;
    if (!cfg.robustness_enabled) return st;
    Image guide = compute_guide(ref_raw, cfg);
    local_stats_3x3(guide, st.means, st.stds);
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
    Image cmeans, cvars;
    local_stats_3x3(guide, cmeans, cvars);
    (void)cvars;
    int nc = guide.c;
    int up = cfg.bayer_mode ? 2 : 1;

    int tny = flow.ny, tnx = flow.nx;

    // Flow-irregularity map S over the tile grid (paper ┬º5.2.3, Alg. 6).
    std::vector<f32> S((size_t)tny * tnx, cfg.r_s2);
    for (int ty = 0; ty < tny; ++ty) {
        for (int tx = 0; tx < tnx; ++tx) {
            f32 mnx = 1e30f, mny = 1e30f, mxx = -1e30f, mxy = -1e30f;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int yy = ty + i, xx = tx + j;
                    if (yy < 0 || yy >= tny || xx < 0 || xx >= tnx) continue;
                    f32 fx = flow.dx(yy, xx), fy = flow.dy(yy, xx);
                    mnx = std::min(mnx, fx); mxx = std::max(mxx, fx);
                    mny = std::min(mny, fy); mxy = std::max(mxy, fy);
                }
            }
            f32 d0 = mxx - mnx, d1 = mxy - mny;
            S[(size_t)ty * tnx + tx] =
                (d0 * d0 + d1 * d1 > cfg.r_Mt * cfg.r_Mt) ? cfg.r_s1 : cfg.r_s2;
        }
    }

    // R at raw resolution (paper ┬º5.2; merge indexes per raw pixel).
    Image R(rh, rw, 1);
    parallel_rows(rh, cfg.num_threads, [&](int y) {
        int ty = std::min(y / std::max(1, tile_size), tny - 1);
        for (int x = 0; x < rw; ++x) {
            int tx = std::min(x / std::max(1, tile_size), tnx - 1);
            f32 fx = flow.dx(ty, tx), fy = flow.dy(ty, tx);

            f32 d_sq = 0.f, sigma_sq = 0.f;
            f32 rm[3], rs[3], cm[3];
            if (!dogson_sample_channels(ref_stats.means, y, x, 0.f, 0.f, up, nc, rm) ||
                !dogson_sample_channels(ref_stats.stds, y, x, 0.f, 0.f, up, nc, rs) ||
                !dogson_sample_channels(cmeans, y, x, fx, fy, up, nc, cm)) {
                R.at(y, x) = 0.f;
                continue;
            }
            for (int c = 0; c < nc; ++c) {
                f32 dp = std::fabs(rm[c] - cm[c]);

                f32 brightness = clampf(rm[c], 0.f, 1.f);
                f32 sigma_t_sq, d_t_sq;
                if (cfg.noise_curves_ready && cfg.noise_std_curve.size() > 1) {
                    int id_noise = (int)std::lround(1000.f * brightness);
                    id_noise = std::clamp(id_noise, 0, (int)cfg.noise_std_curve.size() - 1);
                    f32 sigma_t = cfg.noise_std_curve[(size_t)id_noise];
                    f32 d_t = cfg.noise_diff_curve[(size_t)id_noise];
                    sigma_t_sq = sigma_t * sigma_t;
                    d_t_sq = d_t * d_t;
                } else {
                    sigma_t_sq = std::max(cfg.alpha * brightness + cfg.beta, 1e-8f);
                    d_t_sq = sigma_t_sq;
                }

                sigma_sq += std::max(rs[c], sigma_t_sq);

                f32 dp_sq = dp * dp;
                f32 shrink = dp_sq / (dp_sq + d_t_sq);
                d_sq += dp_sq * shrink * shrink;
            }
            f32 s = S[(size_t)ty * tnx + tx];
            R.at(y, x) = clampf(s * std::exp(-d_sq / std::max(sigma_sq, 1e-8f)) - cfg.r_t, 0.f, 1.f);
        }
    });

    // Alg. 9: 5x5 local minimum at raw resolution.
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
