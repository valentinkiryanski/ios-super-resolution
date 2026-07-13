#include "pipeline.h"
#include "stages.h"
#include "dng_writer.h"
#include "noise_curves.h"
#include "snr_tuning.h"
#include <vector>
#include <filesystem>

#ifdef HHSR_USE_VULKAN
#include "gpu/gpu_merge.h"
#endif

namespace hhsr {

namespace fs = std::filesystem;

Image process_burst(const std::vector<Image>& burst, const Config& cfg,
                    const ProgressFn& progress) {
    if (burst.empty()) return Image();
    const Image& ref = burst[0];
    int n = (int)burst.size();
    Config work = cfg;
    tune_config_snr(ref, work);
    if (!work.noise_curves_ready) build_noise_curves(work);

    int tile_size = work.bm_tile_sizes.empty() ? 16 : work.bm_tile_sizes[0];

    auto report = [&](const std::string& s, float f) { if (progress) progress(s, f); };

    // --- Reference-frame precomputation (Alg. 1 setup) ---
    report("Reference: grey + alignment prep", 0.02f);
    Image ref_grey = work.align_full_res
        ? compute_grey_align(ref, work.bayer_mode, work.num_threads)
        : compute_grey_decimate(ref, work.bayer_mode);
    AlignmentPrep ref_align = init_alignment(ref_grey, work);
    ref_grey = Image();

    report("Reference: local stats", 0.05f);
    RefStats ref_stats = init_robustness(ref, work);

    int Hs = (int)std::lround(work.scale * ref.h);
    int Ws = (int)std::lround(work.scale * ref.w);
    int nch = work.bayer_mode ? 3 : 1;
    Image num(Hs, Ws, nch), den(Hs, Ws, nch);
    Image accumulated_r;
    if (work.accumulated_robustness_enabled) accumulated_r = Image(ref.h, ref.w, 1);

    // --- Accumulate each comparison frame J_2..J_N ---
    for (int k = 1; k < n; ++k) {
        float base = 0.05f + 0.85f * (float)(k - 1) / std::max(1, n - 1);
        report("Frame " + std::to_string(k + 1) + ": align", base);
        const Image& comp = burst[k];
        Image comp_grey = work.align_full_res
            ? compute_grey_align(comp, work.bayer_mode, work.num_threads)
            : compute_grey_decimate(comp, work.bayer_mode);

        FlowField flow = align(ref_align, comp_grey, work);
        Image rob = compute_robustness(comp, ref_stats, flow, tile_size, work);
        if (work.accumulated_robustness_enabled && rob.h == accumulated_r.h && rob.w == accumulated_r.w) {
            for (size_t i = 0; i < accumulated_r.data.size(); ++i) accumulated_r.data[i] += rob.data[i];
        }
        CovField covs = estimate_kernels(comp, work);
        merge_comp(comp, flow, covs, rob, tile_size, num, den, work);
    }

    // --- Merge the reference frame itself (Alg. 11) ---
    report("Reference: merge", 0.92f);
    CovField ref_covs = estimate_kernels(ref, work);
    merge_ref(ref, ref_covs, num, den, work,
              work.accumulated_robustness_enabled ? &accumulated_r : nullptr);

    // --- Normalize num/den (and apply white balance for bayer) ---
    report("Normalizing", 0.96f);
    Image out(Hs, Ws, nch);
    for (int y = 0; y < Hs; ++y) {
        for (int x = 0; x < Ws; ++x) {
            for (int ch = 0; ch < nch; ++ch) {
                size_t i = ((size_t)y * Ws + x) * nch + ch;
                f32 d = den.data[i];
                f32 v = (d > 1e-8f) ? num.data[i] / d : 0.f;
                if (work.bayer_mode) v *= work.white_balance[ch]; // green-normalized gains
                out.data[i] = v;
            }
        }
    }
    return out;
}

Image process_burst_to_dng(const std::vector<Image>& burst, const Config& cfg,
                           const std::string& dng_path, const ProgressFn& progress,
                           int maxPreviewDim) {
    if (burst.empty()) return Image();
    const Image& ref = burst[0];
    int n = (int)burst.size();
    Config work = cfg;
    tune_config_snr(ref, work);
    if (!work.noise_curves_ready) build_noise_curves(work);
    int tile_size = work.bm_tile_sizes.empty() ? 16 : work.bm_tile_sizes[0];
    int nch = work.bayer_mode ? 3 : 1;
    auto report = [&](const std::string& s, float f) { if (progress) progress(s, f); };

    // --- Reference precomputation ---
    report("Reference: grey + alignment prep", 0.02f);
    Image ref_grey = work.align_full_res
        ? compute_grey_align(ref, work.bayer_mode, work.num_threads)
        : compute_grey_decimate(ref, work.bayer_mode);

    std::string align_cache;
    {
        std::error_code ec;
        fs::path cache = fs::path(dng_path).parent_path() /
                         (fs::path(dng_path).stem().string() + "_align_cache");
        fs::remove_all(cache, ec);
        fs::create_directories(cache, ec);
        align_cache = cache.string();
    }
    AlignmentPrep ref_align = init_alignment(ref_grey, work, align_cache);
    ref_grey = Image();
    RefStats ref_stats = init_robustness(ref, work);
    CovField ref_covs = estimate_kernels(ref, work);

    // --- Precompute per comparison frame (align + robustness + kernels) ---
    std::vector<FrameData> frames(n - 1);
    Image accumulated_r;
    if (work.accumulated_robustness_enabled) accumulated_r = Image(ref.h, ref.w, 1);
    for (int k = 1; k < n; ++k) {
        report("Frame " + std::to_string(k + 1) + ": analyze",
               0.03f + 0.50f * (float)(k - 1) / std::max(1, n - 1));
        Image comp_grey = work.align_full_res
            ? compute_grey_align(burst[k], work.bayer_mode, work.num_threads)
            : compute_grey_decimate(burst[k], work.bayer_mode);
        FrameData& fd = frames[k - 1];
        fd.flow = align(ref_align, comp_grey, work);
        fd.robustness = compute_robustness(burst[k], ref_stats, fd.flow, tile_size, work);
        if (work.accumulated_robustness_enabled &&
            fd.robustness.h == accumulated_r.h && fd.robustness.w == accumulated_r.w) {
            for (size_t i = 0; i < accumulated_r.data.size(); ++i) accumulated_r.data[i] += fd.robustness.data[i];
        }
        fd.covs = estimate_kernels(burst[k], work);
    }

    int Hs = (int)std::lround(work.scale * ref.h);
    int Ws = (int)std::lround(work.scale * ref.w);

    // Optional Vulkan GPU acceleration for the merge stage.
    bool gpu_active = false;
#ifdef HHSR_USE_VULKAN
    GpuMerger gpu;
    if (work.use_gpu && gpu.init() && gpu.upload_frames(burst, frames, ref_covs, work)) {
        gpu_active = true;
        report("GPU merge enabled", 0.54f);
    }
#endif

    DngStreamWriter writer;
    if (!writer.open(dng_path, Ws, Hs, "HandheldSR-x2", work.orientation,
                     work.has_color_matrix ? work.color_matrix : nullptr,
                     work.bayer_mode ? work.white_balance : nullptr,
                     work.bake_srgb)) {
        report("Error: cannot open output DNG", 1.0f);
        return Image();
    }

    // Downscaled sRGB-linear preview for on-screen display.
    float pscale = std::min(1.f, (float)maxPreviewDim / std::max(Hs, Ws));
    int ph = std::max(1, (int)(Hs * pscale));
    int pw = std::max(1, (int)(Ws * pscale));
    Image preview(ph, pw, 3);

    // Row-band height targeting ~48 MB of num+den float buffers.
    size_t bytes_per_row = (size_t)Ws * nch * 4 * 2;
    int band_rows = (int)std::max<size_t>(8, (48u * 1024u * 1024u) / std::max<size_t>(1, bytes_per_row));
    band_rows = std::min(band_rows, Hs);
    std::vector<uint16_t> row16((size_t)band_rows * Ws * 3);

    for (int y0 = 0; y0 < Hs; y0 += band_rows) {
        int bh = std::min(band_rows, Hs - y0);
        Image num_band(bh, Ws, nch), den_band(bh, Ws, nch);

        bool merged_on_gpu = false;
#ifdef HHSR_USE_VULKAN
        if (gpu_active) merged_on_gpu = gpu.merge_band(y0, num_band, den_band, tile_size, work);
#endif
        if (!merged_on_gpu) {
            for (int k = 1; k < n; ++k) {
                const FrameData& fd = frames[k - 1];
                merge_comp_band(burst[k], fd.flow, fd.covs, fd.robustness, tile_size,
                                num_band, den_band, y0, work);
            }
            merge_ref_band(ref, ref_covs, num_band, den_band, y0, work,
                           work.accumulated_robustness_enabled ? &accumulated_r : nullptr);
        }

        auto to_srgb = [](f32 v) {
            v = clampf(v, 0.f, 1.f);
            return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
        };
        for (int i = 0; i < bh; ++i) {
            int gy = y0 + i;
            int py = std::min(ph - 1, (int)(gy * pscale));
            for (int x = 0; x < Ws; ++x) {
                size_t base = ((size_t)i * Ws + x) * 3;
                // Camera-native linear values from the merge.
                f32 cn[3] = {0, 0, 0};
                for (int ch = 0; ch < nch; ++ch) {
                    f32 d = den_band.at(i, x, ch);
                    cn[ch] = (d > 1e-8f) ? num_band.at(i, x, ch) / d : 0.f;
                }
                f32 outc[3];
                if (work.bake_srgb && nch >= 3) {
                    // White balance, then camera-RGB -> linear sRGB matrix.
                    f32 wr = cn[0] * work.white_balance[0];
                    f32 wg = cn[1] * work.white_balance[1];
                    f32 wb = cn[2] * work.white_balance[2];
                    const f32* m = work.cam_to_srgb; // identity if unknown
                    outc[0] = m[0] * wr + m[1] * wg + m[2] * wb;
                    outc[1] = m[3] * wr + m[4] * wg + m[5] * wb;
                    outc[2] = m[6] * wr + m[7] * wg + m[8] * wb;
                } else if (nch >= 3) {
                    outc[0] = cn[0]; outc[1] = cn[1]; outc[2] = cn[2];
                } else {
                    outc[0] = outc[1] = outc[2] = cn[0];
                }
                for (int k = 0; k < 3; ++k) {
                    f32 v = work.bake_srgb ? to_srgb(outc[k]) : clampf(outc[k], 0.f, 1.f);
                    row16[base + k] = (uint16_t)(v * 65535.f + 0.5f);
                    if (k == 0) preview.at(py, std::min(pw - 1, (int)(x * pscale)), 0) = v;
                    else if (k == 1) preview.at(py, std::min(pw - 1, (int)(x * pscale)), 1) = v;
                    else preview.at(py, std::min(pw - 1, (int)(x * pscale)), 2) = v;
                }
            }
        }
        writer.write_rows(row16.data(), bh);
        report("Merging output", 0.55f + 0.42f * (float)(y0 + bh) / Hs);
    }

    writer.close();
#ifdef HHSR_USE_VULKAN
    if (gpu_active) gpu.release();
#endif
    report("Done", 1.0f);
    return preview;
}

} // namespace hhsr
