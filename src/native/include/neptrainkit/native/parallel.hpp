#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace neptrainkit {
namespace native {

namespace detail {

inline bool& in_parallel_region_flag() noexcept {
    thread_local bool in_parallel_region = false;
    return in_parallel_region;
}

struct ParallelRegionGuard {
    bool previous;

    ParallelRegionGuard() noexcept : previous(in_parallel_region_flag()) {
        in_parallel_region_flag() = true;
    }

    ~ParallelRegionGuard() noexcept {
        in_parallel_region_flag() = previous;
    }

    ParallelRegionGuard(const ParallelRegionGuard&) = delete;
    ParallelRegionGuard& operator=(const ParallelRegionGuard&) = delete;
};

template <typename Func>
inline void invoke_chunk(Func& fn, std::size_t begin, std::size_t end, int worker_id) {
    if constexpr (std::is_invocable_v<Func&, std::size_t, std::size_t, int>) {
        fn(begin, end, worker_id);
    } else {
        fn(begin, end);
    }
}

inline std::pair<std::size_t, std::size_t> static_chunk_bounds(
    std::size_t count,
    int parts,
    int worker
) noexcept {
    const std::size_t total_parts = static_cast<std::size_t>(parts);
    const std::size_t index = static_cast<std::size_t>(worker);
    const std::size_t base = count / total_parts;
    const std::size_t remainder = count % total_parts;
    const std::size_t begin = index * base + std::min(index, remainder);
    const std::size_t end = begin + base + (index < remainder ? 1u : 0u);
    return {begin, end};
}

}  // namespace detail

inline bool in_parallel_region() noexcept {
    return detail::in_parallel_region_flag();
}

inline int default_worker_count() noexcept {
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        if (*env) {
            const long parsed = std::strtol(env, nullptr, 10);
            if (parsed > 0) {
                return static_cast<int>(std::min<long>(parsed, 256));
            }
        }
    }
    int workers = 1;
#ifdef _OPENMP
    workers = omp_get_max_threads();
#else
    const unsigned hardware = std::thread::hardware_concurrency();
    workers = hardware > 0 ? static_cast<int>(hardware) : 1;
#endif
    return std::max(1, std::min(workers, 256));
}

inline int resolve_worker_count(
    std::size_t count,
    int requested_workers = 0,
    std::size_t min_chunk = 1
) noexcept {
    if (count == 0 || in_parallel_region()) {
        return 1;
    }
    int workers = requested_workers > 0 ? requested_workers : default_worker_count();
    workers = std::max(1, std::min(workers, 256));
    const std::size_t grain = std::max<std::size_t>(min_chunk, 1);
    const std::size_t max_parts = count / grain;
    if (max_parts <= 1) {
        return 1;
    }
    return static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(workers), max_parts));
}

inline std::size_t adaptive_dynamic_chunk_size(
    std::size_t count,
    int workers,
    std::size_t max_chunk = 8
) noexcept {
    if (count == 0 || workers <= 1) {
        return std::max<std::size_t>(count, 1);
    }
    const std::size_t target_chunks = static_cast<std::size_t>(workers) * 4u;
    const std::size_t chunk = count / std::max<std::size_t>(target_chunks, 1u);
    return std::max<std::size_t>(1u, std::min<std::size_t>(max_chunk, chunk));
}

// Partition [0, count) into contiguous static chunks across worker threads.
// Uses OpenMP when _OPENMP is defined and falls back to std::thread otherwise.
// Nested parallel calls run inline on the current thread to avoid oversubscription.
template <typename Func>
inline void parallel_for_chunks(
    std::size_t count,
    int requested_workers,
    Func&& fn,
    std::size_t min_chunk = 1
) {
    if (count == 0) {
        return;
    }
    const int workers = resolve_worker_count(count, requested_workers, min_chunk);
    if (workers <= 1) {
        detail::invoke_chunk(fn, 0, count, 0);
        return;
    }

    std::mutex exception_mutex;
    std::exception_ptr first_exception = nullptr;
    auto capture_exception = [&](std::exception_ptr ep) noexcept {
        std::lock_guard<std::mutex> lock(exception_mutex);
        if (!first_exception) {
            first_exception = ep;
        }
    };

#ifdef _OPENMP
    {
        #pragma omp parallel num_threads(workers)
        {
            detail::ParallelRegionGuard guard;
            const int active_workers = omp_get_num_threads();
            const int worker = omp_get_thread_num();
            const auto bounds = detail::static_chunk_bounds(count, active_workers, worker);
            if (bounds.first < bounds.second) {
                try {
                    detail::invoke_chunk(fn, bounds.first, bounds.second, worker);
                } catch (...) {
                    capture_exception(std::current_exception());
                }
            }
        }
    }
#else
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers - 1));
    try {
        for (int worker = 1; worker < workers; ++worker) {
            const auto bounds = detail::static_chunk_bounds(count, workers, worker);
            pool.emplace_back([&, bounds, worker]() noexcept {
                detail::ParallelRegionGuard guard;
                if (bounds.first >= bounds.second) {
                    return;
                }
                try {
                    detail::invoke_chunk(fn, bounds.first, bounds.second, worker);
                } catch (...) {
                    capture_exception(std::current_exception());
                }
            });
        }
    } catch (...) {
        for (auto& thread : pool) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        throw;
    }

    {
        detail::ParallelRegionGuard guard;
        const auto bounds = detail::static_chunk_bounds(count, workers, 0);
        if (bounds.first < bounds.second) {
            try {
                detail::invoke_chunk(fn, bounds.first, bounds.second, 0);
            } catch (...) {
                capture_exception(std::current_exception());
            }
        }
    }

    for (auto& thread : pool) {
        if (thread.joinable()) {
            thread.join();
        }
    }
#endif

    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

// Partition [0, count) dynamically in chunks of size `chunk_size` for
// workloads with uneven per-item cost (e.g. variable-size structures/frames).
template <typename Func>
inline void parallel_for_dynamic_chunks(
    std::size_t count,
    int requested_workers,
    std::size_t chunk_size,
    Func&& fn
) {
    if (count == 0) {
        return;
    }
    const std::size_t safe_chunk = std::max<std::size_t>(chunk_size, 1u);
    const int workers = resolve_worker_count(count, requested_workers, safe_chunk);
    if (workers <= 1) {
        detail::invoke_chunk(fn, 0, count, 0);
        return;
    }

    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex exception_mutex;
    std::exception_ptr first_exception = nullptr;

    auto capture_exception = [&](std::exception_ptr ep) noexcept {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(exception_mutex);
        if (!first_exception) {
            first_exception = ep;
        }
    };

    auto run_worker = [&](int worker) noexcept {
        detail::ParallelRegionGuard guard;
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    break;
                }
                const std::size_t begin = next.fetch_add(safe_chunk, std::memory_order_relaxed);
                if (begin >= count) {
                    break;
                }
                const std::size_t end = std::min(count, begin + safe_chunk);
                detail::invoke_chunk(fn, begin, end, worker);
            }
        } catch (...) {
            capture_exception(std::current_exception());
        }
    };

#ifdef _OPENMP
    {
        #pragma omp parallel num_threads(workers)
        {
            run_worker(omp_get_thread_num());
        }
    }
#else
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers - 1));
    try {
        for (int worker = 1; worker < workers; ++worker) {
            pool.emplace_back([&, worker]() noexcept {
                run_worker(worker);
            });
        }
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        for (auto& thread : pool) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        throw;
    }

    run_worker(0);

    for (auto& thread : pool) {
        if (thread.joinable()) {
            thread.join();
        }
    }
#endif

    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

}  // namespace native
}  // namespace neptrainkit
