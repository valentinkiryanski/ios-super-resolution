#include "stages.h"
#include "fft_util.h"
#include "parallel.h"
#include <cmath>
#include <vector>
#include <algorithm>

namespace hhsr {

namespace {

static void fft2d(std::vector<c64>& data, int h, int w, bool inverse) {
    std::vector<c64> row((size_t)w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) row[(size_t)x] = data[(size_t)y * w + x];
        fft1d(row, inverse);
        for (int x = 0; x < w; ++x) data[(size_t)y * w + x] = row[(size_t)x];
    }
    row.assign((size_t)h, c64(0.f, 0.f));
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) row[(size_t)y] = data[(size_t)y * w + x];
        fft1d(row, inverse);
        for (int y = 0; y < h; ++y) data[(size_t)y * w + x] = row[(size_t)y];
    }
}

static void fftshift2d(std::vector<c64>& data, int h, int w) {
    auto swap_quad = [&](int y0, int x0, int y1, int x1) {
        for (int y = 0; y < h / 2; ++y) {
            for (int x = 0; x < w / 2; ++x) {
                std::swap(data[(size_t)(y0 + y) * w + (x0 + x)],
                          data[(size_t)(y1 + y) * w + (x1 + x)]);
            }
        }
    };
    swap_quad(0, 0, h / 2, w / 2);
    swap_quad(0, w / 2, h / 2, 0);
}

static void extract_ref_patch(const Image& ref_lvl, int ref_y0, int ref_x0,
                              int search_size, int search_radius,
                              std::vector<f32>& ref_patch) {
    ref_patch.assign((size_t)search_size * search_size, 0.f);
    for (int y = 0; y < search_size; ++y) {
        for (int x = 0; x < search_size; ++x) {
            int ry = ref_y0 + y - search_radius, rx = ref_x0 + x - search_radius;
            if (ref_lvl.inside(ry, rx))
                ref_patch[(size_t)y * search_size + x] = ref_lvl.at(ry, rx);
        }
    }
}

static void fft_forward_patch(const std::vector<f32>& patch, int search_size,
                              std::vector<c64>& out_fft) {
    out_fft.resize((size_t)search_size * search_size);
    for (int i = 0; i < search_size * search_size; ++i)
        out_fft[(size_t)i] = c64(patch[(size_t)i], 0.f);
    fft2d(out_fft, search_size, search_size, false);
}

static void build_mov_l2_table(const std::vector<f32>& mov_patch, int search_size,
                               int tile_size, std::vector<f32>& l2_table) {
    const int corr_size = search_size - tile_size + 1;
    l2_table.resize((size_t)corr_size * corr_size);
    const int stride = search_size;
    const int iw = search_size + 1;
    std::vector<f32> integ((size_t)(search_size + 1) * (search_size + 1), 0.f);
    for (int y = 0; y < search_size; ++y) {
        for (int x = 0; x < search_size; ++x) {
            f32 v = mov_patch[(size_t)y * stride + x];
            int idx = (y + 1) * iw + (x + 1);
            integ[(size_t)idx] = v * v + integ[(size_t)(idx - iw)] + integ[(size_t)(idx - 1)] -
                                 integ[(size_t)(idx - iw - 1)];
        }
    }
    for (int dy = 0; dy < corr_size; ++dy) {
        for (int dx = 0; dx < corr_size; ++dx) {
            int y1 = dy + tile_size, x1 = dx + tile_size;
            f32 s = integ[(size_t)y1 * iw + x1] - integ[(size_t)dy * iw + x1] -
                    integ[(size_t)y1 * iw + dx] + integ[(size_t)dy * iw + dx];
            l2_table[(size_t)dy * corr_size + dx] = s;
        }
    }
}

struct L2TileWork {
    std::vector<f32> ref_patch, mov_patch, l2_table;
    std::vector<c64> ref_fft, mov_fft, corr;
    int search_size = 0;

    void ensure(int ss) {
        if (search_size == ss) return;
        search_size = ss;
        const size_t n = (size_t)ss * ss;
        ref_patch.resize(n);
        mov_patch.resize(n);
        ref_fft.resize(n);
        mov_fft.resize(n);
        corr.resize(n);
    }
};

} // namespace

void precompute_ref_l2_ffts(const Image& ref_lvl, int tile_size, int search_radius,
                            std::vector<std::vector<c64>>& out, int num_threads) {
    const int ny = ref_lvl.h / tile_size;
    const int nx = ref_lvl.w / tile_size;
    const int search_size = 2 * search_radius + tile_size;
    out.assign((size_t)ny * nx, {});
    parallel_rows(ny, num_threads, [&](int ty) {
        thread_local L2TileWork work;
        work.ensure(search_size);
        for (int tx = 0; tx < nx; ++tx) {
            extract_ref_patch(ref_lvl, ty * tile_size, tx * tile_size,
                              search_size, search_radius, work.ref_patch);
            fft_forward_patch(work.ref_patch, search_size, out[(size_t)ty * nx + tx]);
        }
    });
}

void block_match_l2_fft(const Image& ref_lvl, const Image& moving_lvl,
                        FlowField& flow, int tile_size, int search_radius,
                        int num_threads,
                        const std::vector<std::vector<c64>>* ref_fft_cache) {
    const int ny = flow.ny, nx = flow.nx;
    const int p = tile_size;
    const int r = search_radius;
    const int search_size = 2 * r + p;
    const int corr_size = 2 * r + 1;
    const bool use_cache = ref_fft_cache && ref_fft_cache->size() == (size_t)ny * nx;

    parallel_rows(ny, num_threads, [&](int ty) {
        thread_local L2TileWork work;
        work.ensure(search_size);
        for (int tx = 0; tx < nx; ++tx) {
            f32 gx = flow.dx(ty, tx), gy = flow.dy(ty, tx);
            int igx = (int)std::lround(gx), igy = (int)std::lround(gy);

            const std::vector<c64>* ref_fft = nullptr;
            if (use_cache)
                ref_fft = &(*ref_fft_cache)[(size_t)ty * nx + tx];
            else {
                extract_ref_patch(ref_lvl, ty * p, tx * p, search_size, r, work.ref_patch);
                fft_forward_patch(work.ref_patch, search_size, work.ref_fft);
                ref_fft = &work.ref_fft;
            }

            int top = ty * p + igy - r, left = tx * p + igx - r;
            for (int y = 0; y < search_size; ++y) {
                for (int x = 0; x < search_size; ++x) {
                    int my = top + y, mx = left + x;
                    my = (int)clampf((f32)my, 0.f, (f32)(moving_lvl.h - 1));
                    mx = (int)clampf((f32)mx, 0.f, (f32)(moving_lvl.w - 1));
                    work.mov_patch[(size_t)y * search_size + x] = moving_lvl.at(my, mx);
                }
            }

            for (int i = 0; i < search_size * search_size; ++i)
                work.mov_fft[i] = c64(work.mov_patch[(size_t)i], 0.f);
            fft2d(work.mov_fft, search_size, search_size, false);

            for (int i = 0; i < search_size * search_size; ++i)
                work.corr[i] = std::conj((*ref_fft)[(size_t)i]) * work.mov_fft[i];
            fft2d(work.corr, search_size, search_size, true);
            fftshift2d(work.corr, search_size, search_size);

            int pre = corr_size;
            int crop = (search_size - 1 - pre) / 2;
            int y0 = crop + 1, x0 = crop + 1;

            build_mov_l2_table(work.mov_patch, search_size, p, work.l2_table);

            f32 best = 1e30f;
            int best_dx = 0, best_dy = 0;
            for (int dy = 0; dy < corr_size; ++dy) {
                for (int dx = 0; dx < corr_size; ++dx) {
                    f32 cval = work.corr[(size_t)(y0 + dy) * search_size + (x0 + dx)].real();
                    f32 l2 = work.l2_table[(size_t)dy * corr_size + dx] - 2.f * cval;
                    if (l2 < best) { best = l2; best_dx = dx; best_dy = dy; }
                }
            }
            flow.dx(ty, tx) = gx + (f32)(best_dx - r);
            flow.dy(ty, tx) = gy + (f32)(best_dy - r);
        }
    });
}

} // namespace hhsr
