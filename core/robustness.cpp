#include "stages.h"
#include "parallel.h"

namespace hhsr {

// Same edge-aware tile-flow sampling strategy as merge.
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

static inline f32 sample_tile_scalar_bilinear(const std::vector<f32>& grid, int h, int w,
                                              f32 y, f32 x) {
    if (w <= 0 || h <= 0) return 0.f;
    x = clampf(x, 0.f, (f32)(w - 1));
    y = clampf(y, 0.f, (f32)(h - 1));
    int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    f32 fx = x - x0, fy = y - y0;

    f32 v00 = grid[(size_t)y0 * w + x0];
    f32 v10 = grid[(size_t)y0 * w + x1];
    f32 v01 = grid[(size_t)y1 * w + x0];
    f32 v11 = grid[(size_t)y1 * w + x1];

    f32 top = v00 * (1.f - fx) + v10 * fx;
    f32 bot = v01 * (1.f - fx) + v11 * fx;
    return top * (1.f - fy) + bot * fy;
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

static inline f32 bilinear(const Image& img, f32 y, f32 x, int ch) {
    y = clampf(y, 0.f, (f32)(img.h - 1));
    x = clampf(x, 0.f, (f32)(img.w - 1));
    int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
    int y1 = std::min(y0 + 1, img.h - 1), x1 = std::min(x0 + 1, img.w - 1);
    f32 fy = y - y0, fx = x - x0;
    f32 top = img.at(y0, x0, ch) * (1 - fx) + img.at(y0, x1, ch) * fx;
    f32 bot = img.at(y1, x0, ch) * (1 - fx) + img.at(y1, x1, ch) * fx;
    return top * (1 - fy) + bot * fy;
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
    int gh = cfg.bayer_mode ? comp_raw.h / 2 : comp_raw.h;
    int gw = cfg.bayer_mode ? comp_raw.w / 2 : comp_raw.w;

    if (!cfg.robustness_enabled) {
        // Neutral robustness of 1 everywhere, at grey resolution.
        Image r(gh, gw, 1);
        std::fill(r.data.begin(), r.data.end(), 1.f);
        return r;
    }

    Image guide = compute_guide(comp_raw, cfg);
    Image cmeans, cvars;
    local_stats_3x3(guide, cmeans, cvars);
    int nc = guide.c;

    // Flow tile size expressed in alignment-grey pixels.
    int gts = std::max(1, tile_size);
    const int guide_up = cfg.bayer_mode ? 2 : 1; // raw px per guide px
    const int flow_up = (cfg.bayer_mode && cfg.align_full_res) ? 1 : guide_up; // raw px per flow px
    const f32 guide_to_flow = (f32)guide_up / (f32)flow_up;
    const f32 flow_to_guide = (f32)flow_up / (f32)guide_up;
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

    // R at grey resolution.
    Image R(gh, gw, 1);
    parallel_rows(gh, cfg.num_threads, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            f32 tgx = ((f32)x * guide_to_flow) / gts;
            f32 tgy = ((f32)y * guide_to_flow) / gts;
            f32 fx = 0.f, fy = 0.f;
            f32 flow_consistency = 1.f;
            sample_flow_edge_aware(flow, tgy, tgx, cfg.r_Mt, fx, fy, flow_consistency);

            f32 d_sq = 0.f, sigma_sq = 0.f;
            for (int c = 0; c < nc; ++c) {
                f32 rm = ref_stats.means.at(std::min(y, ref_stats.means.h - 1),
                                            std::min(x, ref_stats.means.w - 1), c);
                f32 cm = bilinear(cmeans, y + fy * flow_to_guide, x + fx * flow_to_guide, c);
                f32 dp = std::fabs(rm - cm);

                // Noise model: sigma^2 = alpha*I + beta (affine). This replaces
                // the Monte-Carlo std/diff curves of the reference with a direct
                // evaluation (documented approximation).
                f32 brightness = clampf(rm, 0.f, 1.f);
                f32 sigma_t_sq = std::max(cfg.alpha * brightness + cfg.beta, 1e-8f);
                f32 d_t_sq = sigma_t_sq;

                f32 sigma_p_sq = ref_stats.stds.at(std::min(y, ref_stats.stds.h - 1),
                                                   std::min(x, ref_stats.stds.w - 1), c);
                sigma_sq += std::max(sigma_p_sq, sigma_t_sq);

                f32 dp_sq = dp * dp;
                f32 shrink = dp_sq / (dp_sq + d_t_sq);
                d_sq += dp_sq * shrink * shrink;
            }
            f32 s = sample_tile_scalar_bilinear(S, tny, tnx, tgy, tgx);
            f32 gate = s * flow_consistency;
            R.at(y, x) = clampf(gate * std::exp(-d_sq / std::max(sigma_sq, 1e-8f)) - cfg.r_t, 0.f, 1.f);
        }
    });

    // Alg. 9: 5x5 local minimum. Returned at grey resolution; merge indexes it
    // in grey coordinates (raw / up), which halves its memory footprint.
    Image r_grey(gh, gw, 1);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            f32 mn = 1e30f;
            for (int i = -2; i <= 2; ++i) {
                int yy = (int)clampf((f32)(y + i), 0.f, (f32)(gh - 1));
                for (int j = -2; j <= 2; ++j) {
                    int xx = (int)clampf((f32)(x + j), 0.f, (f32)(gw - 1));
                    mn = std::min(mn, R.at(yy, xx));
                }
            }
            r_grey.at(y, x) = mn;
        }
    }
    return r_grey;
}

} // namespace hhsr
