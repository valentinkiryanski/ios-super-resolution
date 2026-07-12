#include "stages.h"
#include "parallel.h"
#include "linalg.h"

namespace hhsr {

namespace {

static inline f32 sample_clamp(const Image& img, f32 y, f32 x) {
    y = clampf(y, 0.f, (f32)(img.h - 1));
    x = clampf(x, 0.f, (f32)(img.w - 1));
    int y0 = (int)std::floor(y), x0 = (int)std::floor(x);
    int y1 = std::min(y0 + 1, img.h - 1), x1 = std::min(x0 + 1, img.w - 1);
    f32 fy = y - y0, fx = x - x0;
    f32 top = img.at(y0, x0) * (1 - fx) + img.at(y0, x1) * fx;
    f32 bot = img.at(y1, x0) * (1 - fx) + img.at(y1, x1) * fx;
    return top * (1 - fy) + bot * fy;
}

// Python upscale_lvl: nearest interpolate tile grid, scale flow by upsampling_factor.
static FlowField upscale_flow_lvl(const FlowField& in, int out_ny, int out_nx,
                                  int new_tile_size, int prev_tile_size,
                                  int upsampling_factor) {
    int repeat = std::max(1, upsampling_factor / std::max(1, new_tile_size / prev_tile_size));
    FlowField out(out_ny, out_nx);
    for (int ty = 0; ty < out_ny; ++ty) {
        for (int tx = 0; tx < out_nx; ++tx) {
            int sy = in.ny > 0 ? std::min(ty / repeat, in.ny - 1) : 0;
            int sx = in.nx > 0 ? std::min(tx / repeat, in.nx - 1) : 0;
            out.dx(ty, tx) = in.dx(sy, sx) * (f32)upsampling_factor;
            out.dy(ty, tx) = in.dy(sy, sx) * (f32)upsampling_factor;
        }
    }
    return out;
}

static int tile_grid(const Image& img, int tile_size, int& ny, int& nx) {
    ny = img.h / tile_size;
    nx = img.w / tile_size;
    return ny * nx;
}

// Spatial L1 block matching (block_matching.py cuda_L1_local_search*).
static void block_match_l1(const Image& ref, const Image& moving,
                           FlowField& flow, int tile_size, int search_radius,
                           int num_threads) {
    const int ny = flow.ny, nx = flow.nx;
    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 gx = flow.dx(ty, tx), gy = flow.dy(ty, tx);
            int igx = (int)std::lround(gx), igy = (int)std::lround(gy);
            int oy = ty * tile_size, ox = tx * tile_size;

            f32 best = 1e30f;
            int best_dx = 0, best_dy = 0;
            for (int sdy = -search_radius; sdy <= search_radius; ++sdy) {
                for (int sdx = -search_radius; sdx <= search_radius; ++sdx) {
                    f32 cost = 0.f;
                    for (int i = 0; i < tile_size; ++i) {
                        int ry = oy + i;
                        if (ry >= ref.h) break;
                        for (int j = 0; j < tile_size; ++j) {
                            int rx = ox + j;
                            if (rx >= ref.w) break;
                            int my = ry + igy + sdy;
                            int mx = rx + igx + sdx;
                            f32 m = 0.f;
                            if (moving.inside(my, mx)) m = moving.at(my, mx);
                            cost += std::fabs(ref.at(ry, rx) - m);
                        }
                    }
                    if (cost < best) { best = cost; best_dx = sdx; best_dy = sdy; }
                }
            }
            flow.dx(ty, tx) = gx + (f32)best_dx;
            flow.dy(ty, tx) = gy + (f32)best_dy;
        }
    });
}

// Per-level ICA (ICA.py): uses precomputed tile Hessian + Sobel gradients.
static void ica_refine_level(const Image& ref, const Image& gradx, const Image& grady,
                             const TileHessian& hess, const Image& moving,
                             FlowField& flow, int tile_size, int n_iter, int num_threads) {
    const int ny = flow.ny, nx = flow.nx;
    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 A00 = hess.v00(ty, tx), A01 = hess.v01(ty, tx), A11 = hess.v11(ty, tx);
            f32 ixx, ixy, iyy;
            if (!invert_sym_2x2(A00, A01, A11, ixx, ixy, iyy)) continue;

            f32 fx = flow.dx(ty, tx), fy = flow.dy(ty, tx);
            int oy = ty * tile_size, ox = tx * tile_size;

            for (int it = 0; it < n_iter; ++it) {
                f32 B0 = 0.f, B1 = 0.f;
                for (int i = 0; i < tile_size; ++i) {
                    int y = oy + i;
                    if (y >= ref.h) break;
                    for (int j = 0; j < tile_size; ++j) {
                        int x = ox + j;
                        if (x >= ref.w) break;
                        f32 lgx = gradx.at(y, x), lgy = grady.at(y, x);
                        f32 mov = sample_clamp(moving, (f32)y + fy, (f32)x + fx);
                        f32 gradt = mov - ref.at(y, x);
                        B0 += -lgx * gradt;
                        B1 += -lgy * gradt;
                    }
                }
                f32 dfx = ixx * B0 + ixy * B1;
                f32 dfy = ixy * B0 + iyy * B1;
                fx += dfx;
                fy += dfy;
            }
            flow.dx(ty, tx) = fx;
            flow.dy(ty, tx) = fy;
        }
    });
}

// Bayer half-res grey: upsample flow/tiles to raw grid. Full-res FFT-grey is already raw.
static FlowField flow_to_raw_grid(const FlowField& grey_flow, bool bayer_mode, bool full_res_grey) {
    if (!bayer_mode || full_res_grey) return grey_flow;
    FlowField out(grey_flow.ny * 2, grey_flow.nx * 2);
    for (int ty = 0; ty < out.ny; ++ty) {
        for (int tx = 0; tx < out.nx; ++tx) {
            int sy = std::min(ty / 2, grey_flow.ny - 1);
            int sx = std::min(tx / 2, grey_flow.nx - 1);
            out.dx(ty, tx) = grey_flow.dx(sy, sx) * 2.f;
            out.dy(ty, tx) = grey_flow.dy(sy, sx) * 2.f;
        }
    }
    return out;
}

static void align_level(const Image& ref_lvl, const Image& moving_lvl,
                        const TileHessian& hess, const Image& gradx, const Image& grady,
                        FlowField& flow, int list_id, int metric_idx, const Config& cfg,
                        const std::vector<std::vector<c64>>* ref_fft_cache) {
    int tile_size = cfg.bm_tile_sizes[list_id];
    int search_radius = cfg.bm_search_radii[list_id];
    const std::string& metric = cfg.bm_metrics[metric_idx];

    if (metric == "L2")
        block_match_l2_fft(ref_lvl, moving_lvl, flow, tile_size, search_radius,
                           cfg.num_threads, ref_fft_cache);
    else
        block_match_l1(ref_lvl, moving_lvl, flow, tile_size, search_radius, cfg.num_threads);

    ica_refine_level(ref_lvl, gradx, grady, hess, moving_lvl, flow,
                     tile_size, cfg.ica_n_iter, cfg.num_threads);
}

} // namespace

AlignmentRef init_alignment(const Image& ref_grey, const Config& cfg) {
    AlignmentRef aref;
    int finest_ts = cfg.bm_tile_sizes.empty() ? 16 : cfg.bm_tile_sizes[0];
    aref.finest_tile_size = finest_ts;

    Image padded = pad_grey_circular(ref_grey, finest_ts);
    aref.pyramid = build_pyramid(padded, cfg.bm_factors, cfg.num_threads);

    int nlev = (int)aref.pyramid.levels.size();
    aref.hessians.resize(nlev);
    aref.gradx_levels.resize(nlev);
    aref.grady_levels.resize(nlev);
    aref.ref_l2_ffts.resize(nlev);
    parallel_rows(nlev, cfg.num_threads, [&](int lvl) {
        int list_id = lvl;
        int ts = cfg.bm_tile_sizes[list_id];
        compute_gradients_sobel_same(aref.pyramid.levels[lvl],
                                     aref.gradx_levels[lvl], aref.grady_levels[lvl],
                                     cfg.num_threads);
        aref.hessians[lvl] = compute_tile_hessian(aref.gradx_levels[lvl], aref.grady_levels[lvl],
                                                  ts, cfg.num_threads);
        if (list_id < (int)cfg.bm_metrics.size() && cfg.bm_metrics[list_id] == "L2") {
            precompute_ref_l2_ffts(aref.pyramid.levels[lvl], ts, cfg.bm_search_radii[list_id],
                                   aref.ref_l2_ffts[lvl], cfg.num_threads);
        }
    });
    return aref;
}

FlowField align_frame(const AlignmentRef& aref, const Image& moving_grey, const Config& cfg) {
    Image moving = pad_grey_circular(moving_grey, aref.finest_tile_size);
    const Image& ref0 = aref.pyramid.levels[0];
    if (moving.h != ref0.h || moving.w != ref0.w)
        pad_grey_to_size(moving, ref0.h, ref0.w, moving);
    Pyramid mov_pyr = build_pyramid(moving, cfg.bm_factors, cfg.num_threads);
    int nlev = (int)aref.pyramid.levels.size();
    FlowField flow;

    for (int l = 0; l < nlev; ++l) {
        int lvl = nlev - 1 - l; // coarse -> fine
        const Image& ref_lvl = aref.pyramid.levels[lvl];
        const Image& mov_lvl = mov_pyr.levels[lvl];
        int list_id = lvl;
        int ts = cfg.bm_tile_sizes[list_id];
        int ny, nx;
        tile_grid(ref_lvl, ts, ny, nx);

        if (flow.nx == 0) {
            flow = FlowField(ny, nx);
        } else {
            int prev_list = lvl + 1;
            int prev_ts = cfg.bm_tile_sizes[prev_list];
            int up_factor = cfg.bm_factors[prev_list];
            flow = upscale_flow_lvl(flow, ny, nx, ts, prev_ts, up_factor);
        }

        const std::vector<std::vector<c64>>* ref_cache = nullptr;
        if (!aref.ref_l2_ffts.empty() && list_id < (int)aref.ref_l2_ffts.size() &&
            !aref.ref_l2_ffts[list_id].empty())
            ref_cache = &aref.ref_l2_ffts[list_id];

        align_level(ref_lvl, mov_lvl, aref.hessians[lvl], aref.gradx_levels[lvl],
                    aref.grady_levels[lvl], flow, list_id, list_id, cfg, ref_cache);
    }

    return flow_to_raw_grid(flow, cfg.bayer_mode, aref.full_res_grey);
}

// Legacy wrapper used by in-memory pipeline.cpp.
FlowField align(const Pyramid& ref_pyr, const Image& ref_grey,
                const Image& moving_grey, const Config& cfg, int tile_size) {
    (void)ref_grey;
    (void)tile_size;
    AlignmentRef aref;
    aref.pyramid = ref_pyr;
    aref.finest_tile_size = cfg.bm_tile_sizes.empty() ? 16 : cfg.bm_tile_sizes[0];
    int nlev = (int)ref_pyr.levels.size();
    aref.hessians.resize(nlev);
    aref.gradx_levels.resize(nlev);
    aref.grady_levels.resize(nlev);
    aref.ref_l2_ffts.resize(nlev);
    parallel_rows(nlev, cfg.num_threads, [&](int lvl) {
        int ts = cfg.bm_tile_sizes[lvl];
        compute_gradients_sobel_same(ref_pyr.levels[lvl], aref.gradx_levels[lvl], aref.grady_levels[lvl],
                                     cfg.num_threads);
        aref.hessians[lvl] = compute_tile_hessian(aref.gradx_levels[lvl], aref.grady_levels[lvl],
                                                  ts, cfg.num_threads);
        if (lvl < (int)cfg.bm_metrics.size() && cfg.bm_metrics[lvl] == "L2") {
            precompute_ref_l2_ffts(ref_pyr.levels[lvl], ts, cfg.bm_search_radii[lvl],
                                   aref.ref_l2_ffts[lvl], cfg.num_threads);
        }
    });
    return align_frame(aref, moving_grey, cfg);
}

} // namespace hhsr
