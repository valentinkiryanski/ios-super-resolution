#include "stages.h"
#include "parallel.h"

namespace hhsr {

static inline int alignment_raw_scale(const Config& cfg) {
    return (cfg.bayer_mode && !cfg.alignment_full_res) ? 2 : 1;
}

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

static inline f32 dogson_quadratic(f32 x) {
    x = std::fabs(x);
    if (x <= 0.5f) return -2.f * x * x + 1.f;
    if (x <= 1.5f) return x * x - 2.5f * x + 1.5f;
    return 0.f;
}

static inline bool dogson_interp(const Image& img, f32 y, f32 x, int ch, f32& out) {
    if (!(y >= 0.f && y < img.h && x >= 0.f && x < img.w)) return false;
    int cy = (int)std::lround(y);
    int cx = (int)std::lround(x);
    f32 acc = 0.f, wacc = 0.f;
    for (int i = -1; i <= 1; ++i) {
        int yy = (int)clampf((f32)(cy + i), 0.f, (f32)(img.h - 1));
        f32 wy = dogson_quadratic((f32)yy - y);
        for (int j = -1; j <= 1; ++j) {
            int xx = (int)clampf((f32)(cx + j), 0.f, (f32)(img.w - 1));
            f32 w = wy * dogson_quadratic((f32)xx - x);
            acc += img.at(yy, xx, ch) * w;
            wacc += w;
        }
    }
    if (wacc <= 1e-8f) return false;
    out = acc / wacc;
    return true;
}

static inline bool sample_stat_raw(const Image& img, f32 raw_y, f32 raw_x,
                                   bool bayer_mode, int ch, f32& out) {
    f32 y = bayer_mode ? (raw_y + 0.5f) / 2.f - 0.5f : raw_y;
    f32 x = bayer_mode ? (raw_x + 0.5f) / 2.f - 0.5f : raw_x;
    return dogson_interp(img, y, x, ch, out);
}

RefStats init_robustness(const Image& ref_raw, const Config& cfg) {
    RefStats st;
    if (!cfg.robustness_enabled) return st;
    Image guide = compute_guide(ref_raw, cfg);
    local_stats_3x3(guide, st.means, st.stds);
    return st;
}

Image compute_robustness(const Image& comp_raw, const RefStats& ref_stats,
                         const FlowField& flow, int tile_size, const Config& cfg) {
    int rh = comp_raw.h;
    int rw = comp_raw.w;

    if (!cfg.robustness_enabled) {
        Image r(rh, rw, 1);
        std::fill(r.data.begin(), r.data.end(), 1.f);
        return r;
    }

    Image guide = compute_guide(comp_raw, cfg);
    Image cmeans, cvars;
    local_stats_3x3(guide, cmeans, cvars);
    int nc = guide.c;

    int align_scale = alignment_raw_scale(cfg);
    int raw_tile = std::max(1, tile_size * align_scale);
    int tny = flow.ny, tnx = flow.nx;

    // Flow-irregularity map S over the tile grid (Alg. 6 penalty).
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
            S[(size_t)ty * tnx + tx] = (d0 * d0 + d1 * d1 > cfg.r_Mt * cfg.r_Mt) ? cfg.r_s1 : cfg.r_s2;
        }
    }

    // R at raw resolution, matching the coordinate basis used by merge.py.
    Image R(rh, rw, 1);
    parallel_rows(rh, cfg.num_threads, [&](int y) {
        int ty = std::min(y / raw_tile, tny - 1);
        for (int x = 0; x < rw; ++x) {
            int tx = std::min(x / raw_tile, tnx - 1);
            f32 fx_raw = flow.dx(ty, tx) * align_scale;
            f32 fy_raw = flow.dy(ty, tx) * align_scale;
            f32 wy = (f32)y + fy_raw;
            f32 wx = (f32)x + fx_raw;

            f32 d_sq = 0.f, sigma_sq = 0.f;
            bool valid = true;
            for (int c = 0; c < nc; ++c) {
                f32 rm = 0.f, cm = 0.f, sigma_p_sq = 0.f;
                if (!sample_stat_raw(ref_stats.means, (f32)y, (f32)x, cfg.bayer_mode, c, rm) ||
                    !sample_stat_raw(cmeans, wy, wx, cfg.bayer_mode, c, cm) ||
                    !sample_stat_raw(ref_stats.stds, (f32)y, (f32)x, cfg.bayer_mode, c, sigma_p_sq)) {
                    valid = false;
                    break;
                }
                f32 dp = std::fabs(rm - cm);

                // Noise model: sigma^2 = alpha*I + beta (affine). This replaces
                // the Monte-Carlo std/diff curves of the reference with a direct
                // evaluation (documented approximation).
                f32 brightness = clampf(rm, 0.f, 1.f);
                f32 sigma_t_sq = std::max(cfg.alpha * brightness + cfg.beta, 1e-8f);
                f32 d_t_sq = sigma_t_sq;

                sigma_sq += std::max(sigma_p_sq, sigma_t_sq);

                f32 dp_sq = dp * dp;
                f32 shrink = dp_sq / (dp_sq + d_t_sq);
                d_sq += dp_sq * shrink * shrink;
            }
            if (!valid) {
                R.at(y, x) = 0.f;
                continue;
            }
            f32 s = S[(size_t)ty * tnx + tx];
            R.at(y, x) = clampf(s * std::exp(-d_sq / std::max(sigma_sq, 1e-8f)) - cfg.r_t, 0.f, 1.f);
        }
    });

    // Alg. 9: 5x5 local minimum, returned at raw resolution like the Python
    // implementation consumed by merge.py.
    Image r_raw(rh, rw, 1);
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
            r_raw.at(y, x) = mn;
        }
    });
    return r_raw;
}

} // namespace hhsr
