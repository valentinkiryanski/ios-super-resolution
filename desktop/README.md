# Handheld Multi-Frame Super-Resolution — Desktop (Windows / Linux / macOS)

Runs the same portable C++ core as the Android port. Ships as **two apps**:

- **`handheld_sr_gui.exe`** — a native Windows GUI: select up to 10 DNGs, click
  **Process**, watch the progress bar, and it saves one final ×2 (e.g. 48 MP) DNG.
- **`handheld_sr.exe`** — a command-line tool (scripting/batch).

**No NVIDIA/CUDA required** — it runs on any CPU (great on a Ryzen 5000), and the
optional Vulkan compute backend runs on **AMD Radeon** GPUs via the AMD Vulkan
driver.

## Quick start (GUI)

1. Double-click **`build.bat`** (or see manual build below).
2. Run **`build\Release\handheld_sr_gui.exe`**.
3. Click **Select DNGs (up to 10)**, choose 2–10 frames of the same scene.
4. *(Optional)* tick **Use GPU (Vulkan)** if you have the Vulkan SDK/AMD driver.
5. Click **Process → Save 48 MP DNG**, pick where to save. The progress bar
   tracks each stage; you get one final DNG when it finishes.

> A 12 MP burst at ×2 produces a **48 MP** DNG. Output size = 2× the input frame
> size, so larger sensors produce even larger outputs.

## Why this instead of the Python repo?

The original Python implementation is **CUDA-only (NVIDIA)**, so it will not run
on AMD Radeon. This C++ port is backend-agnostic: CPU by default, Vulkan (AMD-
compatible) optionally.

## Prerequisites (Windows, your Ryzen 5000 + Radeon)

1. **Visual Studio 2019/2022** with the "Desktop development with C++" workload
   (or MinGW-w64), and **CMake ≥ 3.20** (bundled with VS).
2. **Git** and an internet connection (LibRaw is fetched & built on first
   configure).
3. *(Optional, for `--gpu`)* the **LunarG Vulkan SDK** (provides Vulkan headers,
   loader and `glslc`). Your AMD driver already provides the Vulkan runtime.
   Without the SDK, build with `-DUSE_VULKAN=OFF` and use the CPU path.

## Build (PowerShell)

```powershell
cd desktop
# Configure (CPU + Vulkan). Omit Vulkan if you don't have the SDK:
cmake -B build -DUSE_VULKAN=ON
#   CPU-only:  cmake -B build -DUSE_VULKAN=OFF
cmake --build build --config Release
```

This builds both:
- `build\Release\handheld_sr_gui.exe` — the desktop GUI (double-click to run).
- `build\Release\handheld_sr.exe` — the command-line tool.

> Tip: if LibRaw's FetchContent build is inconvenient, install it via vcpkg
> (`vcpkg install libraw:x64-windows`) and configure with
> `-DUSE_LIBRAW_VCPKG=ON -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake`.

## Run

```powershell
# Quick smoke test (no input files needed):
.\build\Release\handheld_sr.exe --synth -o out.dng

# Real burst (2–N DNGs of the same scene), CPU:
.\build\Release\handheld_sr.exe -o out.dng frame1.dng frame2.dng frame3.dng

# Use the AMD GPU (Vulkan) with automatic CPU fallback:
.\build\Release\handheld_sr.exe -o out.dng *.dng --gpu

# Options: --scale 2   --threads N   --gpu   --synth
```

Open `out.dng` (a 16-bit Linear DNG) in RawTherapee, darktable, or Photoshop/ACR.

## Notes for a 12 GB RAM machine

- The output is streamed to the DNG in row-bands, so the (up to 48 MP) result
  never fully lives in RAM. Peak memory is dominated by the resident per-frame
  data (each input frame + its covariances/robustness).
- **Phone-sized DNGs (~12 MP): comfortable** on 12 GB, even with 10 frames.
- **Large-sensor DNGs (24–50 MP):** use fewer frames (e.g. 3–5) to stay within
  RAM, or reduce `--scale`. The `--gpu` path additionally keeps frame buffers in
  GPU/shared memory; if you hit limits, drop `--gpu` or reduce frame count.
- The CPU path is the verified one. The Vulkan path is experimental and not yet
  device-validated — if `--gpu` output looks wrong, rerun without it.

## Troubleshooting

- **"could not decode input files"**: LibRaw wasn't enabled/built. Re-run cmake
  configure and check the FetchContent step succeeded (needs network + Git).
- **Vulkan disabled at configure**: install the Vulkan SDK (for `glslc`) or build
  with `-DUSE_VULKAN=OFF`.
- **LibRaw link error (`raw` vs `raw_r`)**: the CMake links whichever target
  LibRaw exports; if your LibRaw version differs, adjust the
  `target_link_libraries` block in `CMakeLists.txt`.
