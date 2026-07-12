// Desktop CLI for the Handheld Multi-Frame Super-Resolution port.
//
// Runs the same portable C++ core used by the Android app. Works on
// Windows/Linux/macOS with any CPU; the optional Vulkan backend runs on AMD
// Radeon (and other) GPUs via the platform Vulkan driver.
//
//   handheld_sr -o out.dng frame1.dng frame2.dng ... [options]
//   handheld_sr --synth -o out.dng            (no input files; synthetic burst)
//
// Options:
//   -o <path>       output DNG path (required)
//   --scale <f>     upscaling factor (default 2)
//   --gpu           use the Vulkan compute merge backend (falls back to CPU)
//   --synth         process an internally generated synthetic burst
//   --threads <n>   CPU worker threads (default: all cores)
//
#include "core/pipeline.h"
#include "core/raw_io.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

using namespace hhsr;

static void usage() {
    std::printf(
        "Usage:\n"
        "  handheld_sr -o out.dng frame1.dng frame2.dng ... [--scale 2] [--gpu] [--threads N]\n"
        "  handheld_sr --synth -o out.dng [--scale 2] [--gpu]\n");
}

int main(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string out;
    float scale = 2.0f;
    bool use_gpu = false, synth = false;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) out = argv[++i];
        else if (a == "--scale" && i + 1 < argc) scale = (float)std::atof(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--gpu") use_gpu = true;
        else if (a == "--synth") synth = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (!a.empty() && a[0] == '-') { std::printf("Unknown option: %s\n", a.c_str()); usage(); return 1; }
        else inputs.push_back(a);
    }

    if (out.empty()) { std::printf("Error: -o <output.dng> is required.\n"); usage(); return 1; }
    if (!synth && inputs.size() < 2) {
        std::printf("Error: provide at least 2 input DNG frames (or use --synth).\n");
        usage();
        return 1;
    }

    Config cfg;
    cfg.scale = scale;
    cfg.bayer_mode = true;
    cfg.use_gpu = use_gpu;
    cfg.num_threads = threads;

    std::vector<Image> burst;
    if (synth) {
        std::printf("Generating synthetic burst (512x512, 8 frames)...\n");
        burst = synth_burst(512, 512, 8);
    } else {
        std::printf("Decoding %zu DNG frames...\n", inputs.size());
        burst = load_raw_burst(inputs, cfg);
        if (burst.empty()) {
            std::printf("Error: could not decode input files. Was LibRaw enabled at build time?\n");
            return 2;
        }
        std::printf("Decoded %zu frames, reference %dx%d.\n", burst.size(), burst[0].w, burst[0].h);
    }

    int last_pct = -1;
    ProgressFn progress = [&](const std::string& stage, float f) {
        int pct = (int)(f * 100.f);
        if (pct != last_pct) {
            last_pct = pct;
            std::printf("\r[%3d%%] %-40s", pct, stage.c_str());
            std::fflush(stdout);
        }
    };

    auto t0 = std::chrono::steady_clock::now();
    Image preview = process_burst_to_dng(burst, cfg, out, progress);
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    std::printf("\n");
    if (preview.w == 0) { std::printf("Processing/DNG write failed.\n"); return 3; }

    int out_h = (int)(scale * burst[0].h), out_w = (int)(scale * burst[0].w);
    std::printf("Done in %.1f s. Wrote %dx%d DNG to: %s\n", secs, out_w, out_h, out.c_str());
    std::printf("Merge backend: %s\n", use_gpu ? "Vulkan (with CPU fallback)" : "CPU");
    return 0;
}
