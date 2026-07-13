#include "stages.h"
#include "align_cache.h"
#include "parallel.h"
#include "fft.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>

namespace hhsr {

namespace fs = std::filesystem;

namespace {

static void compute_hessian_images(const Image& gradx, const Image& grady,
                                   int tile_size, int ny, int nx,
                                   std::vector<f32>& hessian) {
    hessian.assign((size_t)ny * nx * 4, 0.f);
    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 h00 = 0, h01 = 0, h11 = 0;
            int oy = ty * tile_size, ox = tx * tile_size;
            for (int i = 0; i < tile_size; ++i) {
                for (int j = 0; j < tile_size; ++j) {
                    f32 gx = gradx.at(oy + i, ox + j);
                    f32 gy = grady.at(oy + i, ox + j);
                    h00 += gx * gx;
                    h01 += gx * gy;
                    h11 += gy * gy;
                }
            }
            size_t b = ((size_t)ty * nx + tx) * 4;
            hessian[b + 0] = h00;
            hessian[b + 1] = h01;
            hessian[b + 2] = h01;
            hessian[b + 3] = h11;
        }
    }
}

static void compute_hessian(const GreyPlane& gradx, const GreyPlane& grady,
                            int tile_size, int ny, int nx,
                            std::vector<f32>& hessian) {
    hessian.assign((size_t)ny * nx * 4, 0.f);
    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 h00 = 0, h01 = 0, h11 = 0;
            int oy = ty * tile_size, ox = tx * tile_size;
            for (int i = 0; i < tile_size; ++i) {
                for (int j = 0; j < tile_size; ++j) {
                    f32 gx = gradx.at(oy + i, ox + j);
                    f32 gy = grady.at(oy + i, ox + j);
                    h00 += gx * gx;
                    h01 += gx * gy;
                    h11 += gy * gy;
                }
            }
            size_t b = ((size_t)ty * nx + tx) * 4;
            hessian[b + 0] = h00;
            hessian[b + 1] = h01;
            hessian[b + 2] = h01;
            hessian[b + 3] = h11;
        }
    }
}

static FlowField upscale_lvl(const FlowField& in, int ny, int nx, int list_id,
                             const Config& cfg) {
    if (list_id + 1 >= (int)cfg.bm_tile_sizes.size()) {
        FlowField out(ny, nx);
        for (int ty = 0; ty < ny; ++ty)
            for (int tx = 0; tx < nx; ++tx) {
                int sy = in.ny > 0 ? std::min(ty, in.ny - 1) : 0;
                int sx = in.nx > 0 ? std::min(tx, in.nx - 1) : 0;
                out.dx(ty, tx) = in.dx(sy, sx);
                out.dy(ty, tx) = in.dy(sy, sx);
            }
        return out;
    }

    int new_ts = cfg.bm_tile_sizes[list_id];
    int prev_ts = cfg.bm_tile_sizes[list_id + 1];
    int up_factor = cfg.bm_factors[list_id + 1];
    int repeat = up_factor / std::max(1, new_ts / std::max(1, prev_ts));

    int up_ny = std::max(1, in.ny * repeat);
    int up_nx = std::max(1, in.nx * repeat);
    FlowField up(up_ny, up_nx);
    for (int ty = 0; ty < up_ny; ++ty) {
        for (int tx = 0; tx < up_nx; ++tx) {
            int sy = std::min(in.ny - 1, ty / std::max(1, repeat));
            int sx = std::min(in.nx - 1, tx / std::max(1, repeat));
            up.dx(ty, tx) = in.dx(sy, sx) * (f32)up_factor;
            up.dy(ty, tx) = in.dy(sy, sx) * (f32)up_factor;
        }
    }

    if (up.ny >= ny && up.nx >= nx) {
        FlowField out(ny, nx);
        for (int ty = 0; ty < ny; ++ty)
            for (int tx = 0; tx < nx; ++tx) {
                out.dx(ty, tx) = up.dx(ty, tx);
                out.dy(ty, tx) = up.dy(ty, tx);
            }
        return out;
    }

    FlowField out(ny, nx);
    for (int ty = 0; ty < ny; ++ty)
        for (int tx = 0; tx < nx; ++tx) {
            if (ty < up.ny && tx < up.nx) {
                out.dx(ty, tx) = up.dx(ty, tx);
                out.dy(ty, tx) = up.dy(ty, tx);
            }
        }
    return out;
}

static void block_match_l1_level(const GreyPlane& ref, const Image& moving,
                                   int tile_size, int search_radius,
                                   FlowField& flow, int num_threads) {
    int ny = flow.ny, nx = flow.nx;
    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 gx = flow.dx(ty, tx), gy = flow.dy(ty, tx);
            int igx = (int)std::lround(gx), igy = (int)std::lround(gy);
            int oy = ty * tile_size, ox = tx * tile_size;
            f32 best = std::numeric_limits<f32>::infinity();
            int bestdx = 0, bestdy = 0;

            for (int sdy = -search_radius; sdy <= search_radius; ++sdy) {
                for (int sdx = -search_radius; sdx <= search_radius; ++sdx) {
                    f32 cost = 0.f;
                    for (int i = 0; i < tile_size; ++i) {
                        int ry = oy + i;
                        if (ry >= ref.h()) break;
                        for (int j = 0; j < tile_size; ++j) {
                            int rx = ox + j;
                            if (rx >= ref.w()) break;
                            int my = ry + igy + sdy, mx = rx + igx + sdx;
                            f32 m = (moving.inside(my, mx)) ? moving.at(my, mx) : 0.f;
                            cost += std::fabs(ref.at(ry, rx) - m);
                        }
                    }
                    if (cost < best) {
                        best = cost;
                        bestdx = sdx;
                        bestdy = sdy;
                    }
                }
            }
            flow.dx(ty, tx) = gx + (f32)bestdx;
            flow.dy(ty, tx) = gy + (f32)bestdy;
        }
    });
}

static void block_match_l2_level(const AlignLevelPrep& prep, const Image& moving,
                                   FlowField& flow, int num_threads) {
    int ny = prep.ny, nx = prep.nx;
    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            const cf* ref_fft = prep.ref_rfft_tile(ty, tx);
            if (!ref_fft) continue;
            f32 gx = flow.dx(ty, tx), gy = flow.dy(ty, tx);
            int dx = 0, dy = 0;
            block_match_l2_tile(ref_fft, prep.patch_P, moving, ty, tx,
                                prep.tile_size, prep.search_radius, gx, gy, dx, dy);
            flow.dx(ty, tx) = gx + (f32)dx;
            flow.dy(ty, tx) = gy + (f32)dy;
        }
    });
}

static void ica_refine_level(const AlignLevelPrep& prep, const Image& moving,
                             FlowField& flow, int n_iter, int num_threads) {
    const GreyPlane& ref = prep.ref_lvl;
    const GreyPlane& gradx = prep.gradx;
    const GreyPlane& grady = prep.grady;
    int tile_size = prep.tile_size;
    int ny = flow.ny, nx = flow.nx;

    parallel_rows(ny, num_threads, [&](int ty) {
        for (int tx = 0; tx < nx; ++tx) {
            size_t hb = ((size_t)ty * nx + tx) * 4;
            f32 h00 = prep.hessian[hb + 0];
            f32 h01 = prep.hessian[hb + 1];
            f32 h11 = prep.hessian[hb + 3];
            f32 det = h00 * h11 - h01 * h01;
            if (std::fabs(det) < 1e-10f) continue;
            f32 inv = 1.f / det;
            f32 ixx = inv * h11, ixy = -inv * h01, iyy = inv * h00;

            int oy = ty * tile_size, ox = tx * tile_size;
            f32 fx = flow.dx(ty, tx), fy = flow.dy(ty, tx);

            for (int it = 0; it < n_iter; ++it) {
                int ifx = (int)fx, ify = (int)fy;
                f32 intpart = 0.f;
                f32 frac_x = std::modf(fx, &intpart);
                f32 frac_y = std::modf(fy, &intpart);
                f32 b0 = 0, b1 = 0;
                for (int i = 0; i < tile_size; ++i) {
                    int gy = oy + i;
                    if (gy >= ref.h()) break;
                    for (int j = 0; j < tile_size; ++j) {
                        int gx = ox + j;
                        if (gx >= ref.w()) break;
                        f32 dxg = gradx.at(gy, gx), dyg = grady.at(gy, gx);
                        int fl_x = gx + ifx, fl_y = gy + ify;
                        f32 m00, m01, m10, m11;
                        if (tile_size == 8) {
                            fl_x = std::clamp(fl_x, 0, moving.w - 1);
                            fl_y = std::clamp(fl_y, 0, moving.h - 1);
                            int cx = std::clamp(fl_x + 1, 0, moving.w - 1);
                            int cy = std::clamp(fl_y + 1, 0, moving.h - 1);
                            m00 = moving.at(fl_y, fl_x);
                            m01 = moving.at(fl_y, cx);
                            m10 = moving.at(cy, fl_x);
                            m11 = moving.at(cy, cx);
                        } else {
                            auto samp = [&](int yy, int xx) -> f32 {
                                return moving.inside(yy, xx) ? moving.at(yy, xx) : 0.f;
                            };
                            m00 = samp(fl_y, fl_x);
                            m01 = samp(fl_y, fl_x + 1);
                            m10 = samp(fl_y + 1, fl_x);
                            m11 = samp(fl_y + 1, fl_x + 1);
                        }
                        f32 top = m00 + (m01 - m00) * frac_x;
                        f32 bot = m10 + (m11 - m10) * frac_x;
                        f32 mov_interp = top + (bot - top) * frac_y;
                        f32 diff = mov_interp - ref.at(gy, gx);
                        b0 -= dxg * diff;
                        b1 -= dyg * diff;
                    }
                }
                fx += inv * (ixx * b0 + ixy * b1);
                fy += inv * (ixy * b0 + iyy * b1);
            }
            flow.dx(ty, tx) = fx;
            flow.dy(ty, tx) = fy;
        }
    });
}

static bool precompute_ref_rfft_disk(const GreyPlane& ref, AlignLevelPrep& L,
                                     const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    if (!write_rfft_cache_header(f, L.ny, L.nx, L.rfft_len)) {
        std::fclose(f);
        return false;
    }

    std::vector<f32> tile((size_t)L.patch_P * L.patch_P, 0.f);
    for (int ty = 0; ty < L.ny; ++ty) {
        for (int tx = 0; tx < L.nx; ++tx) {
            int oy = ty * L.tile_size, ox = tx * L.tile_size;
            std::fill(tile.begin(), tile.end(), 0.f);
            for (int i = 0; i < L.tile_size; ++i)
                for (int j = 0; j < L.tile_size; ++j)
                    tile[(size_t)i * L.patch_P + j] = ref.at(oy + i, ox + j);
            auto rf = rfft2_real_patch(tile, L.patch_P, L.patch_P);
            if ((int)rf.size() != L.rfft_len || !write_rfft_tile(f, rf)) {
                std::fclose(f);
                return false;
            }
        }
    }
    std::fclose(f);
    if (!L.ref_rfft.map_readonly(path)) return false;
    size_t expected = kRfftFileHeaderBytes +
                      (size_t)L.ny * L.nx * (size_t)L.rfft_len * sizeof(cf);
    return L.ref_rfft.size >= expected;
}

static void precompute_ref_rfft_ram(const GreyPlane& ref, AlignLevelPrep& L) {
    L.ref_rfft_ram.resize((size_t)L.ny * L.nx * L.rfft_len);
    std::vector<f32> tile((size_t)L.patch_P * L.patch_P, 0.f);
    for (int ty = 0; ty < L.ny; ++ty) {
        for (int tx = 0; tx < L.nx; ++tx) {
            int oy = ty * L.tile_size, ox = tx * L.tile_size;
            std::fill(tile.begin(), tile.end(), 0.f);
            for (int i = 0; i < L.tile_size; ++i)
                for (int j = 0; j < L.tile_size; ++j)
                    tile[(size_t)i * L.patch_P + j] = ref.at(oy + i, ox + j);
            auto rf = rfft2_real_patch(tile, L.patch_P, L.patch_P);
            std::copy(rf.begin(), rf.end(),
                      L.ref_rfft_ram.begin() + (size_t)(ty * L.nx + tx) * L.rfft_len);
        }
    }
}

} // namespace

AlignmentPrep init_alignment(const Image& ref_grey, const Config& cfg,
                             const std::string& cache_dir) {
    AlignmentPrep prep;
    prep.cache_dir = cache_dir;
    if (ref_grey.h <= 0 || ref_grey.w <= 0) return prep;

    const bool use_disk = !cache_dir.empty();
    if (use_disk) {
        std::error_code ec;
        fs::create_directories(cache_dir, ec);
    }

    int tileSize = cfg.bm_tile_sizes.empty() ? 16 : cfg.bm_tile_sizes[0];
    int padH = (ref_grey.h % tileSize != 0) ? (tileSize - ref_grey.h % tileSize) : 0;
    int padW = (ref_grey.w % tileSize != 0) ? (tileSize - ref_grey.w % tileSize) : 0;
    Image padded = circular_pad_br(ref_grey, padH, padW);
    Pyramid pyr = build_pyramid(padded, cfg.bm_factors);
    int nlev = (int)pyr.levels.size();
    prep.levels.resize((size_t)nlev);

    for (int lvl = 0; lvl < nlev; ++lvl) {
        AlignLevelPrep& L = prep.levels[(size_t)lvl];
        Image ref_img = std::move(pyr.levels[(size_t)lvl]);
        L.tile_size = (lvl < (int)cfg.bm_tile_sizes.size())
                          ? cfg.bm_tile_sizes[(size_t)lvl] : tileSize;
        L.search_radius = (lvl < (int)cfg.bm_search_radii.size())
                              ? cfg.bm_search_radii[(size_t)lvl] : 2;
        if (L.tile_size <= 0 || ref_img.h <= 0 || ref_img.w <= 0) continue;
        L.ny = ref_img.h / L.tile_size;
        L.nx = ref_img.w / L.tile_size;
        L.patch_P = L.tile_size + 2 * L.search_radius;
        L.rfft_len = L.patch_P * (L.patch_P / 2 + 1);
        if (L.ny <= 0 || L.nx <= 0) continue;

        Image gradx_img, grady_img;
        compute_sobel_grad_same(ref_img, gradx_img, grady_img);
        compute_hessian_images(gradx_img, grady_img, L.tile_size, L.ny, L.nx, L.hessian);

        std::string lvl_dir;
        if (use_disk) {
            lvl_dir = (fs::path(cache_dir) / ("lvl" + std::to_string(lvl))).string();
            std::error_code ec;
            fs::create_directories(lvl_dir, ec);
            if (!L.ref_lvl.spill(std::move(ref_img), lvl_dir + "/ref.bin") ||
                !L.gradx.spill(std::move(gradx_img), lvl_dir + "/gradx.bin") ||
                !L.grady.spill(std::move(grady_img), lvl_dir + "/grady.bin") ||
                !precompute_ref_rfft_disk(L.ref_lvl, L, lvl_dir + "/rfft.bin")) {
                prep.release();
                return AlignmentPrep();
            }
        } else {
            L.ref_lvl.adopt(std::move(ref_img));
            L.gradx.adopt(std::move(gradx_img));
            L.grady.adopt(std::move(grady_img));
            compute_hessian(L.gradx, L.grady, L.tile_size, L.ny, L.nx, L.hessian);
            precompute_ref_rfft_ram(L.ref_lvl, L);
        }
    }
    return prep;
}

FlowField align(const AlignmentPrep& ref_prep, const Image& moving_grey,
                const Config& cfg) {
    if (ref_prep.levels.empty() || moving_grey.h <= 0 || moving_grey.w <= 0)
        return FlowField();

    Pyramid mov_pyr = build_pyramid(moving_grey, cfg.bm_factors);
    int nlev = (int)ref_prep.levels.size();
    if ((int)mov_pyr.levels.size() != nlev) return FlowField();

    FlowField flow;

    for (int lvl = nlev - 1; lvl >= 0; --lvl) {
        const AlignLevelPrep& prep = ref_prep.levels[(size_t)lvl];
        if (prep.ny <= 0 || prep.nx <= 0) continue;
        const Image& moving = mov_pyr.levels[(size_t)lvl];
        if (moving.h <= 0 || moving.w <= 0) continue;
        int list_id = lvl;
        bool use_l1 = (lvl < (int)cfg.bm_metrics.size() && cfg.bm_metrics[(size_t)lvl] == "L1");

        if (flow.nx == 0) {
            flow = FlowField(prep.ny, prep.nx);
        } else {
            flow = upscale_lvl(flow, prep.ny, prep.nx, list_id, cfg);
        }

        if (use_l1) {
            block_match_l1_level(prep.ref_lvl, moving, prep.tile_size,
                                 prep.search_radius, flow, cfg.num_threads);
        } else {
            block_match_l2_level(prep, moving, flow, cfg.num_threads);
        }
        ica_refine_level(prep, moving, flow, cfg.ica_n_iter, cfg.num_threads);
    }
    return flow;
}

} // namespace hhsr
