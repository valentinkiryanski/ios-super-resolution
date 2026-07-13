#pragma once
//
// Row-parallel for loops. On Apple platforms uses GCD (reuses a worker pool);
// std::thread per call was spawning hundreds of threads during band merge.
//
#include <functional>
#include <algorithm>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace hhsr {

inline int resolve_threads(int requested) {
    if (requested > 0) return requested;
    unsigned hc = std::thread::hardware_concurrency();
    int n = hc == 0 ? 4 : (int)hc;
#ifdef __APPLE__
    // Cap at 6 performance cores ΓÇö avoids oversubscription and thermal spikes.
    n = std::min(n, 6);
#endif
    return n;
}

inline void parallel_rows(int rows, int num_threads, const std::function<void(int)>& body) {
    if (rows <= 0) return;
#ifdef __APPLE__
    const int nt = resolve_threads(num_threads);
    // One chunk per worker ΓÇö fewer GCD dispatches, less overhead/energy.
    const int chunk = std::max(1, (rows + nt - 1) / nt);
    const int nblocks = (rows + chunk - 1) / chunk;
    dispatch_apply((size_t)nblocks,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t bi) {
        int y0 = (int)bi * chunk;
        int y1 = std::min(y0 + chunk, rows);
        for (int y = y0; y < y1; ++y) body(y);
    });
#else
    int nt = resolve_threads(num_threads);
    if (nt <= 1 || rows <= 1) {
        for (int y = 0; y < rows; ++y) body(y);
        return;
    }
    nt = std::min(nt, rows);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    int chunk = (rows + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        int y0 = t * chunk;
        int y1 = std::min(y0 + chunk, rows);
        if (y0 >= y1) break;
        pool.emplace_back([y0, y1, &body]() {
            for (int y = y0; y < y1; ++y) body(y);
        });
    }
    for (auto& th : pool) th.join();
#endif
}

} // namespace hhsr
