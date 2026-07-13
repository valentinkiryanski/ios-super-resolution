#include "align_cache.h"

#include <cstdio>
#include <cstring>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hhsr {

namespace {

constexpr char kGreyMagic[8] = "HHSRGREY";
constexpr char kRfftMagic[8] = "HHSRRFFT";

} // namespace

MmapBlob::MmapBlob(MmapBlob&& o) noexcept
    : data(o.data), size(o.size), fd(o.fd) {
    o.data = nullptr;
    o.size = 0;
    o.fd = -1;
}

MmapBlob& MmapBlob::operator=(MmapBlob&& o) noexcept {
    if (this != &o) {
        unmap();
        data = o.data;
        size = o.size;
        fd = o.fd;
        o.data = nullptr;
        o.size = 0;
        o.fd = -1;
    }
    return *this;
}

void MmapBlob::unmap() {
#ifndef _WIN32
    if (data && data != MAP_FAILED) {
        munmap(data, size);
    }
    if (fd >= 0) close(fd);
#endif
    data = nullptr;
    size = 0;
    fd = -1;
}

bool MmapBlob::map_readonly(const std::string& path) {
    unmap();
#ifndef _WIN32
    fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        unmap();
        return false;
    }
    size = (size_t)st.st_size;
    data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) {
        unmap();
        return false;
    }
    return true;
#else
    (void)path;
    return false;
#endif
}

const f32* GreyPlane::ptr() const {
    if (h_ <= 0 || w_ <= 0) return nullptr;
    if (!owned_.empty()) return owned_.data();
    if (!mapped_.empty())
        return (const f32*)((const char*)mapped_.bytes() + kGreyFileHeaderBytes);
    return nullptr;
}

f32 GreyPlane::at(int y, int x) const {
    const f32* p = ptr();
    if (!p) return 0.f;
    y = std::clamp(y, 0, h_ - 1);
    x = std::clamp(x, 0, w_ - 1);
    return p[(size_t)y * w_ + x];
}

void GreyPlane::reset() {
    h_ = w_ = 0;
    owned_.clear();
    owned_.shrink_to_fit();
    mapped_.unmap();
}

void GreyPlane::adopt(Image&& img) {
    reset();
    if (img.h <= 0 || img.w <= 0) return;
    h_ = img.h;
    w_ = img.w;
    owned_ = std::move(img.data);
}

bool write_grey_plane(const std::string& path, int h, int w, const f32* data) {
    if (!data || h <= 0 || w <= 0) return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fwrite(kGreyMagic, 1, 8, f);
    int32_t dims[2] = {(int32_t)h, (int32_t)w};
    std::fwrite(dims, sizeof(int32_t), 2, f);
    size_t n = (size_t)h * w;
    size_t wrote = std::fwrite(data, sizeof(f32), n, f);
    std::fclose(f);
    return wrote == n;
}

bool GreyPlane::spill(Image&& img, const std::string& path) {
    if (img.h <= 0 || img.w <= 0 || img.data.empty()) return false;
    if (!write_grey_plane(path, img.h, img.w, img.data.data())) return false;
    int h = img.h, w = img.w;
    img = Image();
    reset();
    if (!mapped_.map_readonly(path)) return false;
    size_t expected = kGreyFileHeaderBytes + (size_t)h * w * sizeof(f32);
    if (mapped_.size < expected) {
        reset();
        return false;
    }
    h_ = h;
    w_ = w;
    return true;
}

bool write_rfft_cache_header(FILE* f, int ny, int nx, int rfft_len) {
    if (!f || ny <= 0 || nx <= 0 || rfft_len <= 0) return false;
    std::fwrite(kRfftMagic, 1, 8, f);
    int32_t hdr[3] = {(int32_t)ny, (int32_t)nx, (int32_t)rfft_len};
    std::fwrite(hdr, sizeof(int32_t), 3, f);
    return true;
}

bool write_rfft_tile(FILE* f, const std::vector<cf>& tile_rfft) {
    if (!f || tile_rfft.empty()) return false;
    size_t wrote = std::fwrite(tile_rfft.data(), sizeof(cf), tile_rfft.size(), f);
    return wrote == tile_rfft.size();
}

} // namespace hhsr
