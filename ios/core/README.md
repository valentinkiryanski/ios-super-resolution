# HHSR Core Library

C++17 implementation of the Handheld Multi-Frame Super Resolution algorithm for iOS.

## Features

- Faithful port of Python reference implementation
- FFT-based block matching using Accelerate framework
- Bilinear flow upscaling matching PyTorch interpolation
- Accumulated robustness denoiser
- Adaptive merge radius and kernel width
- Monte Carlo noise model support
- Optimized for Apple A16 GPU (iPhone 15)

## Building

Use CMake to build the static library:

```bash
mkdir build && cd build
cmake ..
make
```

## Usage

```cpp
#include "stages.h"

// Initialize config
hhsr::Config cfg;
cfg.scale = 2.0f;
cfg.bayer_mode = true;

// Process burst
hhsr::Image result = hhsr::process_burst(ref_raw, comp_raws, cfg);
```

## Algorithm Stages

1. **Grey Pyramid** - Compute grayscale images and Gaussian pyramid
2. **Alignment** - Multi-scale block matching + ICA refinement
3. **Robustness** - Flow irregularity estimation
4. **Kernels** - Steerable covariance matrix estimation
5. **Merge** - Accumulation with adaptive kernels

## Numerical Equivalence

This implementation aims for numerical equivalence with the Python reference:
- Same mathematical operations
- Same iteration order
- Same coordinate conventions
- Same interpolation methods
