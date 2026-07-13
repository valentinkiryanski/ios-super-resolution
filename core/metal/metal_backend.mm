#include "metal_backend.h"

#ifdef __APPLE__
#import <Metal/Metal.h>
#endif

namespace hhsr {

static MetalBackend g_metal;

MetalBackend& metal_backend() { return g_metal; }

bool MetalBackend::init() {
#ifdef __APPLE__
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    available = (device != nil);
    return available;
#else
    available = false;
    return false;
#endif
}

void MetalBackend::shutdown() {
    available = false;
}

bool MetalBackend::merge_comp_band(const Image& comp_raw, const FlowField& flow,
                                   const CovField& covs, const Image& robustness,
                                   int tile_size, Image& num_band, Image& den_band,
                                   int y0, const Config& cfg) {
    (void)comp_raw; (void)flow; (void)covs; (void)robustness;
    (void)tile_size; (void)num_band; (void)den_band; (void)y0; (void)cfg;
    // Shader implementation pending — CPU merge is always used for now.
    return false;
}

} // namespace hhsr
