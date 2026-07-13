#pragma once
//
// Disk-backed mmap storage for large alignment prep buffers (ref pyramid,
// gradients, precomputed ref rfft2 tiles). Keeps Python init_alignment parity
// without holding ~100+ MB in RAM on device.
//
#include "types.h"
#include "fft.h"
#include <cstdint>
#include <string>
#include <vector>

namespace hhsr {

constexpr size_t kGreyFileHeaderBytes = 16; // magic(8) + h,w int32
constexpr size_t kRfftFileHeaderBytes = 20; // magic(8) + ny,nx,rfft_len int32

struct MmapBlob {
    void* data = nullptr;
    size_t size = 0;
    int fd = -1;

    MmapBlob() = default;
    ~MmapBlob() { unmap(); }
    MmapBlob(const MmapBlob&) = delete;
    MmapBlob& operator=(const MmapBlob&) = delete;
    MmapBlob(MmapBlob&& o) noexcept;
    MmapBlob& operator=(MmapBlob&& o) noexcept;

    void unmap();
    bool map_readonly(const std::string& path);
    const void* bytes() const { return data; }
    bool empty() const { return !data || size == 0; }
};

// Single-channel grey plane: either owned RAM or mmap'd from disk.
class GreyPlane {
public:
    int h() const { return h_; }
    int w() const { return w_; }
    bool empty() const { return h_ <= 0 || w_ <= 0 || !ptr(); }

    f32 at(int y, int x) const;

    void reset();
    void adopt(Image&& img);
    bool spill(Image&& img, const std::string& path);

private:
    int h_ = 0, w_ = 0;
    std::vector<f32> owned_;
    MmapBlob mapped_;

    const f32* ptr() const;
};

bool write_grey_plane(const std::string& path, int h, int w, const f32* data);
bool write_rfft_cache_header(FILE* f, int ny, int nx, int rfft_len);
bool write_rfft_tile(FILE* f, const std::vector<cf>& tile_rfft);

} // namespace hhsr
