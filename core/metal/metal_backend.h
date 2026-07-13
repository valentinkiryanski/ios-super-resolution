#pragma once
// Metal compute backend interface. CPU paths remain the algorithm ground truth;
// Metal kernels may accelerate FFT tile batches and merge bands when enabled.
#include "../types.h"

namespace hhsr {

struct MetalBackend {
    bool available = false;

    bool init();
    void shutdown();

    // Returns true if a Metal merge band was executed (otherwise caller uses CPU).
    bool merge_comp_band(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                         const Image& robustness, int tile_size,
                         Image& num_band, Image& den_band, int y0, const Config& cfg);
};

MetalBackend& metal_backend();

} // namespace hhsr
