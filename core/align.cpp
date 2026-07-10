#include "stages.h"
#include "parallel.h"
#include "linalg.h"

namespace hhsr {

// Bilinear sample with clamp-to-edge.
static inline f32 sample(const Image& img, f32 y, f32 x) {
    y = clampf(y, 0.f, (f32)(img.h - 1));
    x = clampf(x, 0.f, (f32)(img.w - 1));
    int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
    int y1 = std::min(y0 + 1, img.h - 1), x1 = std::min(x0 + 1, img.w - 1);
    f32 fy = y - y0, fx = x - x0;
    f32 top = img.at(y0, x0) * (1 - fx) + img.at(y0, x1) * fx;
    f32 bot = img.at(y1, x0) * (1 - fx) + img.at(y1, x1) * fx;
    return top * (1 - fy) + bot * fy;
}

static inline bool quadratic_peak_2d(const std::vector<f32>& costs, int search_w,
                                     int best_sx, int best_sy,
                                     f32& off_x, f32& off_y) {
    static const f32 A11[9] = {
        0.25f, -0.5f, 0.25f,
        0.5f,  -1.0f, 0.5f,
        0.25f, -0.5f, 0.25f
    };
    static const f32 A22[9] = {
        0.25f,  0.5f, 0.25f,
       -0.5f,  -1.0f, -0.5f,
        0.25f,  0.5f, 0.25f
    };
    static const f32 A12[9] = {
        0.25f, 0.f, -0.25f,
        0.f,   0.f,  0.f,
       -0.25f, 0.f,  0.25f
    };
    static const f32 B1[9] = {
       -0.125f, 0.f, 0.125f,
       -0.25f,  0.f, 0.25f,
       -0.125f, 0.f, 0.125f
    };
    static const f32 B2[9] = {
       -0.125f, -0.25f, -0.125f,
        0.f,     0.f,    0.f,
        0.125f,  0.25f,  0.125f
    };

    f32 a11 = 0.f, a22 = 0.f, a12 = 0.f, b1 = 0.f, b2 = 0.f;
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx, ++k) {
            f32 v = costs[(size_t)(best_sy + dy) * search_w + (best_sx + dx)];
            a11 += A11[k] * v; a22 += A22[k] * v; a12 += A12[k] * v;
            b1 += B1[k] * v;   b2 += B2[k] * v;
        }
    }

    a11 = std::max(a11, 0.f);
    a22 = std::max(a22, 0.f);
    f32 det = a11 * a22 - a12 * a12;
    if (det < 0.f) {
        a12 = 0.f;
        det = a11 * a22;
    }
    if (std::fabs(det) <= 1e-8f) return false;

    f32 mux = (a22 * b1 - a12 * b2) / det;
    f32 muy = (a11 * b2 - a12 * b1) / det;
    if (std::fabs(mux) > 1.f || std::fabs(muy) > 1.f) return false;

    off_x = -mux;
    off_y = -muy;
    return true;
}

// Block matching at one pyramid level. `init` provides a per-tile flow guess
// (already scaled to this level's pixels). Returns refined per-tile flow.
static FlowField block_match_level(const Image& ref, const Image& moving,
                                   int tile_size, int search_radius,
                                   const FlowField& init, bool use_l1,
                                   f32 peak_threshold, int num_threads) {
    int ny = std::max(1, ref.h / tile_size);
    int nx = std::max(1, ref.w / tile_size);
    FlowField flow(ny, nx);
    int search_w = 2 * search_radius + 1;

    parallel_rows(ny, num_threads, [&](int ty) {
        std::vector<f32> costs(use_l1 ? 0 : (size_t)search_w * search_w, 0.f);
        for (int tx = 0; tx < nx; ++tx) {
            f32 gx = init.nx > 0 ? init.dx(std::min(ty, init.ny - 1), std::min(tx, init.nx - 1)) : 0.f;
            f32 gy = init.nx > 0 ? init.dy(std::min(ty, init.ny - 1), std::min(tx, init.nx - 1)) : 0.f;
            f32 search_gx = std::round(gx);
            f32 search_gy = std::round(gy);

            int oy = ty * tile_size, ox = tx * tile_size;
            f32 best = 1e30f, worst = -1e30f, bestdx = gx, bestdy = gy;
            int best_sx = 0, best_sy = 0;

            for (int sdy = -search_radius; sdy <= search_radius; ++sdy) {
                for (int sdx = -search_radius; sdx <= search_radius; ++sdx) {
                    f32 fdx = search_gx + sdx, fdy = search_gy + sdy;
                    f32 cost = 0.f;
                    for (int i = 0; i < tile_size; ++i) {
                        int ry = oy + i;
                        if (ry >= ref.h) break;
                        for (int j = 0; j < tile_size; ++j) {
                            int rx = ox + j;
                            if (rx >= ref.w) break;
                            f32 m = sample(moving, ry + fdy, rx + fdx);
                            f32 d = ref.at(ry, rx) - m;
                            cost += use_l1 ? std::fabs(d) : d * d;
                        }
                    }
                    if (!use_l1)
                        costs[(size_t)(sdy + search_radius) * search_w + (sdx + search_radius)] = cost;
                    worst = std::max(worst, cost);
                    if (cost < best) {
                        best = cost;
                        bestdx = fdx;
                        bestdy = fdy;
                        best_sx = sdx;
                        best_sy = sdy;
                    }
                }
            }
            if (!use_l1) {
                bool reject = peak_threshold > 0.f && best + peak_threshold > worst;
                if (best_sx <= -search_radius || best_sx >= search_radius ||
                    best_sy <= -search_radius || best_sy >= search_radius) {
                    reject = true;
                }
                if (reject) {
                    bestdx = gx;
                    bestdy = gy;
                } else {
                    f32 off_x = 0.f, off_y = 0.f;
                    if (quadratic_peak_2d(costs, search_w,
                                          best_sx + search_radius,
                                          best_sy + search_radius,
                                          off_x, off_y)) {
                        bestdx += off_x;
                        bestdy += off_y;
                    }
                }
            }
            flow.dx(ty, tx) = bestdx;
            flow.dy(ty, tx) = bestdy;
        }
    });
    return flow;
}

static FlowField upscale_flow_level(const FlowField& in, int ny, int nx,
                                    int new_tile_size, int prev_tile_size,
                                    int upsampling_factor) {
    int div = std::max(1, new_tile_size / std::max(1, prev_tile_size));
    int repeat = std::max(1, upsampling_factor / div);
    FlowField out(ny, nx);
    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            int sy = in.ny > 0 ? std::min(ty / repeat, in.ny - 1) : 0;
            int sx = in.nx > 0 ? std::min(tx / repeat, in.nx - 1) : 0;
            out.dx(ty, tx) = in.dx(sy, sx) * (f32)upsampling_factor;
            out.dy(ty, tx) = in.dy(sy, sx) * (f32)upsampling_factor;
        }
    }
    return out;
}

// Inverse-compositional Lucas-Kanade (ICA) refinement.
// Uses cached reference Sobel gradients and per-tile Hessians.
static void ica_refine(const Image& ref, const Image& gradx, const Image& grady,
                       const TileHessian& hess, const Image& moving,
                       FlowField& flow, int tile_size, int n_iter, int num_threads) {
    int ny = flow.ny, nx = flow.nx;
    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            int oy = ty * tile_size, ox = tx * tile_size;

            f32 ixx, ixy, iyy;
            if (!invert_sym_2x2(hess.v00(ty, tx), hess.v01(ty, tx), hess.v11(ty, tx),
                                 ixx, ixy, iyy)) continue;

            f32 fx = flow.dx(ty, tx), fy = flow.dy(ty, tx);
            for (int it = 0; it < n_iter; ++it) {
                f32 b0 = 0, b1 = 0;
                for (int i = 0; i < tile_size; ++i) {
                    int y = oy + i;
                    if (y >= gradx.h) break;
                    for (int j = 0; j < tile_size; ++j) {
                        int x = ox + j;
                        if (x >= gradx.w) break;
                        f32 dxg = gradx.at(y, x), dyg = grady.at(y, x);
                        f32 diff = sample(moving, y + fy, x + fx) - ref.at(y, x);
                        b0 += dxg * diff; b1 += dyg * diff;
                    }
                }
                // delta = H^-1 b
                f32 ddx = ixx * b0 + ixy * b1;
                f32 ddy = ixy * b0 + iyy * b1;
                fx -= ddx; fy -= ddy;
            }
            flow.dx(ty, tx) = fx;
            flow.dy(ty, tx) = fy;
        }
    });
}

static FlowField refine_level_ica(const Image& ref, const Image& moving,
                                  const Image& gradx, const Image& grady,
                                  const TileHessian& hess, FlowField flow,
                                  int tile_size, int n_iter, int num_threads) {
    ica_refine(ref, gradx, grady, hess, moving, flow, tile_size, n_iter, num_threads);
    return flow;
}

AlignmentRef init_alignment(const Image& ref_grey, const Config& cfg, int tile_size) {
    AlignmentRef aref;
    aref.tile_size = tile_size;
    aref.tile_sizes = cfg.bm_tile_sizes;
    if (aref.tile_sizes.empty()) aref.tile_sizes = {tile_size};
    Image ref_padded = pad_grey_circular(ref_grey, tile_size);
    aref.pyramid = build_pyramid(ref_padded, cfg.bm_factors);

    int nlev = (int)aref.pyramid.levels.size();
    while ((int)aref.tile_sizes.size() < nlev)
        aref.tile_sizes.push_back(aref.tile_sizes.back());
    aref.gradx_levels.resize(nlev);
    aref.grady_levels.resize(nlev);
    aref.hessians.resize(nlev);
    for (int lvl = 0; lvl < nlev; ++lvl) {
        int ts = std::max(4, aref.tile_sizes[lvl]);
        aref.pyramid.levels[lvl] = pad_grey_circular(aref.pyramid.levels[lvl], ts);
        compute_gradients_sobel_same(aref.pyramid.levels[lvl],
                                     aref.gradx_levels[lvl], aref.grady_levels[lvl]);
        aref.hessians[lvl] = compute_tile_hessian(aref.gradx_levels[lvl],
                                                  aref.grady_levels[lvl],
                                                  ts, cfg.num_threads);
    }
    return aref;
}

FlowField align_frame(const AlignmentRef& aref, const Image& moving_grey, const Config& cfg) {
    int tile_size = aref.tile_size;
    Image moving_padded = pad_grey_circular(moving_grey, tile_size);
    Pyramid mov_pyr = build_pyramid(moving_padded, cfg.bm_factors);
    int nlev = (int)aref.pyramid.levels.size();
    for (int lvl = 0; lvl < nlev; ++lvl) {
        int ts = std::max(4, aref.tile_sizes[lvl]);
        mov_pyr.levels[lvl] = pad_grey_circular(mov_pyr.levels[lvl], ts);
    }

    FlowField flow; // empty => zero init at coarsest level

    // Coarse (last) -> fine (first).
    for (int lvl = nlev - 1; lvl >= 0; --lvl) {
        const Image& r = aref.pyramid.levels[lvl];
        const Image& m = mov_pyr.levels[lvl];
        int ts = std::max(4, aref.tile_sizes[lvl]);
        int radius = (lvl < (int)cfg.bm_search_radii.size()) ? cfg.bm_search_radii[lvl] : 2;
        bool use_l1 = cfg.bm_l1_finest && (lvl == 0);

        int ny = std::max(1, r.h / ts);
        int nx = std::max(1, r.w / ts);

        FlowField init = (flow.nx == 0) ? FlowField(ny, nx)
                                        : upscale_flow_level(flow, ny, nx,
                                              ts,
                                              aref.tile_sizes[lvl + 1],
                                              cfg.bm_factors[lvl + 1]);
        flow = block_match_level(r, m, ts, radius, init, use_l1,
                                 cfg.bm_peak_threshold, cfg.num_threads);
        flow = refine_level_ica(r, m, aref.gradx_levels[lvl], aref.grady_levels[lvl],
                                aref.hessians[lvl], flow, ts, cfg.ica_n_iter, cfg.num_threads);
    }
    return flow;
}

FlowField align(const Pyramid& ref_pyr, const Image& ref_grey,
                const Image& moving_grey, const Config& cfg, int tile_size) {
    (void)ref_pyr;
    AlignmentRef aref = init_alignment(ref_grey, cfg, tile_size);
    return align_frame(aref, moving_grey, cfg);
}

} // namespace hhsr
