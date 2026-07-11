#include "parallel.h"
#include <thread>

namespace hhsr {

int get_num_threads(int requested) {
    if (requested > 0) return requested;
    return std::max(1, (int)std::thread::hardware_concurrency());
}

} // namespace hhsr
