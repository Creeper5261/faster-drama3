#include "expert_team.hpp"
#if defined(__aarch64__)
#include <arm_acle.h>
#else
#include <immintrin.h>
#endif

namespace fd3 {
namespace {
inline void spin_pause() noexcept {
#if defined(__aarch64__)
    __yield();
#else
    _mm_pause();
#endif
}
}

bool ExpertTeam::assist() noexcept {
    int n = available.load(std::memory_order_relaxed);
    while (n > 0) {
        // A successful claim pins this job until unfinished is
        // decremented. A stale observation cannot pin an old context.
        if (!available.compare_exchange_weak(n, n-1, std::memory_order_acquire,
                                              std::memory_order_relaxed)) continue;
        invoke(context, n-1);
        unfinished.fetch_sub(1, std::memory_order_release);
        n = available.load(std::memory_order_relaxed);
    }
    return n >= 0;
}

void ExpertTeam::worker() noexcept {
    while (assist()) {
        // Bridge short gaps between adjacent CUDA layers, then park
        // while a session is idle, waiting for input or in prefill.
        for (int i=0; i<14000 && !available.load(std::memory_order_relaxed); ++i)
            spin_pause();
        available.wait(0, std::memory_order_relaxed);
    }
}

void ExpertTeam::stop() noexcept {
    available.store(-1, std::memory_order_release);
    available.notify_all();
    for (auto& worker : workers) worker.join();
    workers.clear();
}

ExpertTeam::ExpertTeam(unsigned participants) { resize(participants); }

void ExpertTeam::resize(unsigned participants) {
    if (!participants) participants = 1;
    if (participants == size()) return;
    if (!workers.empty()) stop();
    available.store(0, std::memory_order_relaxed);
    workers.reserve(participants-1);
    try {
        for (unsigned i=1; i<participants; ++i)
            workers.emplace_back([this] { worker(); });
    } catch (...) {
        stop();
        throw;
    }
}
ExpertTeam::~ExpertTeam() { stop(); }

int ExpertTeam::join_optional(bool cancel) noexcept {
    // This exchange races only with claims. Each successful claim must
    // decrement unfinished exactly once. The dropped remainder is never
    // invoked, and the next publication resets the count.
    int dropped = cancel ? available.exchange(0, std::memory_order_acq_rel) : 0;
    while (unfinished.load(std::memory_order_acquire) != dropped) spin_pause();
    return dropped;
}

void ExpertTeam::execute(int count) noexcept {
    unfinished.store(count, std::memory_order_relaxed);
    available.store(count, std::memory_order_release);
    available.notify_all();
    assist();
    while (unfinished.load(std::memory_order_acquire)) spin_pause();
}
} // namespace fd3
