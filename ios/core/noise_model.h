#pragma once
#include "types.h"

namespace hhsr {

// Initialize noise model curves in config
void init_noise_model(Config& cfg);

// Interpolate noise model at given brightness
void get_noise_model(float brightness, const Config& cfg, float& sigma, float& diff);

} // namespace hhsr
