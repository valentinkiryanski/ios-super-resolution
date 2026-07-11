#include "stages.h"
#include "parallel.h"
#include <Accelerate/Accelerate.h>
#include <vector>
#include <complex>
#include <cmath>

namespace hhsr {

// Complex number structure for FFT operations
struct Complex {
    float real;
    float imag;
    
    Complex() : real(0.f), imag(0.f) {}
    Complex(float r, float i) : real(r), imag(i) {}
    
    Complex operator*(const Complex& other) const {
        return Complex(real * other.real - imag * other.imag,
                       real * other.imag + imag * other.real);
    }
    
    Complex operator+(const Complex& other) const {
        return Complex(real + other.real, imag + other.imag);
    }
    
    Complex operator-(const Complex& other) const {
        return Complex(real - other.real, imag - other.imag);
    }
    
    Complex& operator+=(const Complex& other) {
        real += other.real;
        imag += other.imag;
        return *this;
    }
    
    Complex conj() const {
        return Complex(real, -imag);
    }
};

// FFT setup using Accelerate framework
struct FFTPlan {
    FFTSetup setup;
    int n;
    int log2n;
    std::vector<float> real_in;
    std::vector<float> imag_in;
    std::vector<float> real_out;
    std::vector<float> imag_out;
    
    FFTPlan(int size) : n(size) {
        log2n = 0;
        int temp = size;
        while (temp > 1) {
            temp >>= 1;
            log2n++;
        }
        
        real_in.resize(size);
        imag_in.resize(size);
        real_out.resize(size);
        imag_out.resize(size);
        
        setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    }
    
    ~FFTPlan() {
        if (setup) vDSP_destroy_fftsetup(setup);
    }
    
    void fft(const std::vector<float>& input, std::vector<Complex>& output) {
        // Split complex format for vDSP
        for (int i = 0; i < n; ++i) {
            real_in[i] = input[i];
            imag_in[i] = 0.f;
        }
        
        DSPSplitComplex split{real_in.data(), imag_in.data()};
        vDSP_fft_zrip(setup, &split, 1, log2n, kFFTDirection_Forward);
        
        output.resize(n / 2 + 1); // RFFT output size
        output[0] = Complex(real_in[0], 0.f); // DC component
        for (int i = 1; i < n / 2; ++i) {
            output[i] = Complex(real_in[i], imag_in[i]);
        }
        output[n / 2] = Complex(real_in[n / 2], 0.f); // Nyquist
    }
    
    void ifft(std::vector<Complex>& input, std::vector<float>& output) {
        output.resize(n);
        
        // Reconstruct split complex
        real_in[0] = input[0].real;
        imag_in[0] = 0.f;
        for (int i = 1; i < n / 2; ++i) {
            real_in[i] = input[i].real;
            imag_in[i] = input[i].imag;
        }
        real_in[n / 2] = input[n / 2].real;
        imag_in[n / 2] = 0.f;
        
        DSPSplitComplex split{real_in.data(), imag_in.data()};
        vDSP_fft_zrip(setup, &split, 1, log2n, kFFTDirection_Inverse);
        
        // Scale by 1/n
        float scale = 1.f / n;
        vDSP_vsmul(real_in.data(), 1, &scale, output.data(), 1, n);
    }
};

// Extract patches based on flow (matches Python's extract_flow_patches)
static std::vector<float> extract_flow_patches(const Image& frame, const FlowField& flow,
                                               int patch_size, int search_radius) {
    int ny = flow.ny, nx = flow.nx;
    int P_search = 2 * search_radius + patch_size;
    std::vector<float> patches((size_t)ny * nx * P_search * P_search);
    
    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            f32 fdx = std::round(flow.dx(ty, tx));
            f32 fdy = std::round(flow.dy(ty, tx));
            
            int top = ty * patch_size + (int)fdy;
            int left = tx * patch_size + (int)fdx;
            
            for (int dy = -search_radius; dy <= search_radius; ++dy) {
                for (int dx = -search_radius; dx <= search_radius; ++dx) {
                    int y = std::clamp(top + dy, 0, frame.h - 1);
                    int x = std::clamp(left + dx, 0, frame.w - 1);
                    
                    int py = dy + search_radius;
                    int px = dx + search_radius;
                    patches[((size_t)ty * nx + tx) * P_search * P_search + py * P_search + px] = frame.at(y, x);
                }
            }
        }
    }
    return patches;
}

// FFT-based block matching L2 (matches Python's align_lvl_block_matching_L2)
static FlowField block_match_fft_l2_impl(const Image& ref, const Image& moving,
                                      int tile_size, int search_radius,
                                      const FlowField& init,
                                      const std::vector<float>& ref_fft_tiles,
                                      f32 peak_threshold, int num_threads) {
    int ny = std::max(1, ref.h / tile_size);
    int nx = std::max(1, ref.w / tile_size);
    FlowField flow(ny, nx);
    
    int search_size = 2 * search_radius + tile_size;
    int corr_size = 2 * search_radius + 1;
    int fft_out_size = search_size / 2 + 1;
    
    // Extract search patches from moving image
    std::vector<float> search_patches = extract_flow_patches(moving, init, tile_size, search_radius);
    
    parallel_rows(ny, num_threads, [&](int ty) {
        FFTPlan plan(search_size);
        
        for (int tx = 0; tx < nx; ++tx) {
            f32 gx = init.nx > 0 ? init.dx(std::min(ty, init.ny - 1), std::min(tx, init.nx - 1)) : 0.f;
            f32 gy = init.nx > 0 ? init.dy(std::min(ty, init.ny - 1), std::min(tx, init.nx - 1)) : 0.f;
            
            // Get reference FFT for this tile (interleaved format)
            const float* ref_fft = &ref_fft_tiles[((size_t)ty * nx + tx) * fft_out_size * search_size * 2];
            
            // Get search patch
            std::vector<float> search_area(search_size * search_size);
            for (int i = 0; i < search_size; ++i) {
                for (int j = 0; j < search_size; ++j) {
                    search_area[i * search_size + j] = search_patches[
                        ((size_t)ty * nx + tx) * search_size * search_size + i * search_size + j];
                }
            }
            
            // FFT of search area
            std::vector<Complex> moving_fft;
            plan.fft(search_area, moving_fft);
            
            // Cross-correlation via FFT (conj(ref) * moving)
            std::vector<Complex> corrs_complex(moving_fft.size());
            for (size_t i = 0; i < moving_fft.size(); ++i) {
                f32 ref_real = ref_fft[i * 2];
                f32 ref_imag = ref_fft[i * 2 + 1];
                // conj(ref) = ref_real - i*ref_imag
                f32 corrs_real = ref_real * moving_fft[i].real + ref_imag * moving_fft[i].imag;
                f32 corrs_imag = ref_real * moving_fft[i].imag - ref_imag * moving_fft[i].real;
                corrs_complex[i] = Complex(corrs_real, corrs_imag);
            }
            
            // IFFT to get spatial correlation
            std::vector<float> corrs;
            plan.ifft(corrs_complex, corrs);
            
            // FFT shift
            std::vector<float> corrs_shifted(search_size * search_size);
            int half = search_size / 2;
            for (int i = 0; i < search_size; ++i) {
                for (int j = 0; j < search_size; ++j) {
                    int si = (i + half) % search_size;
                    int sj = (j + half) % search_size;
                    corrs_shifted[i * search_size + j] = corrs[si * search_size + sj];
                }
            }
            
            // Crop to valid region (matches Python cropping logic)
            int pre_crop_size = search_size;
            int crop = (pre_crop_size - 1 - corr_size) / 2;
            std::vector<float> corrs_cropped(corr_size * corr_size);
            for (int i = 0; i < corr_size; ++i) {
                for (int j = 0; j < corr_size; ++j) {
                    corrs_cropped[i * corr_size + j] = corrs_shifted[(crop + 1 + i) * search_size + (crop + 1 + j)];
                }
            }
            
            // Compute L2 norm of search patches (box filter)
            std::vector<float> L2_search(corr_size * corr_size, 0.f);
            for (int i = 0; i < corr_size; ++i) {
                for (int j = 0; j < corr_size; ++j) {
                    f32 sum = 0.f;
                    for (int pi = 0; pi < tile_size; ++pi) {
                        for (int pj = 0; pj < tile_size; ++pj) {
                            int si = i + pi;
                            int sj = j + pj;
                            if (si < search_size && sj < search_size) {
                                f32 v = search_area[si * search_size + sj];
                                sum += v * v;
                            }
                        }
                    }
                    L2_search[i * corr_size + j] = sum;
                }
            }
            
            // Final L2 error computation
            std::vector<float> L2_error(corr_size * corr_size);
            for (size_t i = 0; i < L2_error.size(); ++i) {
                L2_error[i] = L2_search[i] - 2.f * corrs_cropped[i];
            }
            
            // Find minimum
            f32 best = 1e30f;
            int best_sx = 0, best_sy = 0;
            for (int i = 0; i < corr_size; ++i) {
                for (int j = 0; j < corr_size; ++j) {
                    if (L2_error[i * corr_size + j] < best) {
                        best = L2_error[i * corr_size + j];
                        best_sx = j;
                        best_sy = i;
                    }
                }
            }
            
            f32 dx = (f32)best_sx - corr_size / 2;
            f32 dy = (f32)best_sy - corr_size / 2;
            
            flow.dx(ty, tx) = gx + dx;
            flow.dy(ty, tx) = gy + dy;
        }
    });
    
    return flow;
}

// Precompute reference tile FFTs (matches Python init_alignment)
// Returns FFT data in interleaved format: [real, imag] for each complex value
static std::vector<float> precompute_ref_fft(const Image& ref, int tile_size, int search_radius) {
    int ny = std::max(1, ref.h / tile_size);
    int nx = std::max(1, ref.w / tile_size);
    int search_size = 2 * search_radius + tile_size;
    int fft_out_size = search_size / 2 + 1;
    
    // Store as interleaved real/imag pairs for easier FFT operations
    std::vector<float> ref_fft((size_t)ny * nx * fft_out_size * search_size * 2);
    
    FFTPlan plan(search_size);
    
    for (int ty = 0; ty < ny; ++ty) {
        for (int tx = 0; tx < nx; ++tx) {
            // Extract and pad reference tile
            std::vector<float> tile(search_size * search_size, 0.f);
            int oy = ty * tile_size, ox = tx * tile_size;
            
            for (int i = 0; i < tile_size; ++i) {
                for (int j = 0; j < tile_size; ++j) {
                    int y = oy + i;
                    int x = ox + j;
                    if (y < ref.h && x < ref.w) {
                        tile[i * search_size + j] = ref.at(y, x);
                    }
                }
            }
            
            // FFT
            std::vector<Complex> fft_out;
            plan.fft(tile, fft_out);
            
            // Store as interleaved real/imag
            size_t base = ((size_t)ty * nx + tx) * fft_out_size * search_size * 2;
            for (size_t i = 0; i < fft_out.size(); ++i) {
                ref_fft[base + i * 2] = fft_out[i].real;
                ref_fft[base + i * 2 + 1] = fft_out[i].imag;
            }
        }
    }
    
    return ref_fft;
}

// Public API: Initialize FFT block matcher
FFTBlockMatcher init_fft_block_matcher(const Image& ref, int tile_size, int search_radius) {
    FFTBlockMatcher matcher;
    matcher.tile_size = tile_size;
    matcher.search_radius = search_radius;
    matcher.search_size = 2 * search_radius + tile_size;
    matcher.fft_out_size = matcher.search_size / 2 + 1;
    matcher.ref_fft_tiles = precompute_ref_fft(ref, tile_size, search_radius);
    return matcher;
}

// Public API: FFT-based block matching L2
FlowField block_match_fft_l2(const FFTBlockMatcher& matcher, const Image& moving,
                              const FlowField& init, f32 peak_threshold, int num_threads) {
    // The reference FFT tiles are precomputed and stored in matcher.ref_fft_tiles
    // We don't need the reference image at runtime since FFTs are precomputed
    return block_match_fft_l2_impl(Image(), moving, matcher.tile_size, matcher.search_radius,
                               init, matcher.ref_fft_tiles, peak_threshold, num_threads);
}

} // namespace hhsr
