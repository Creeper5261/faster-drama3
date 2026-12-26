#pragma once
#include <atomic>
#include <thread>
#include <type_traits>
#include <vector>

namespace fd3 {
// One producer (the request thread), which also processes tiles. Other
// workers claim work only when available: a descheduled worker need not
// cross a barrier on each gate, activation pack and down projection.
class ExpertTeam {
    alignas(64) std::atomic<int> available{0};
    alignas(64) std::atomic<int> unfinished{0};
    alignas(64) void* context{};
    void (*invoke)(void*, int) noexcept{};
    std::vector<std::thread> workers;

    bool assist() noexcept;
    void worker() noexcept;
    void stop() noexcept;
    void execute(int count) noexcept;

public:
    explicit ExpertTeam(unsigned participants);
    ~ExpertTeam();
    // Owner only, between requests. One participant is the caller.
    void resize(unsigned participants);
    unsigned size() const noexcept { return unsigned(workers.size())+1; }

    template<class F>
    void run(int count, F fn) noexcept {
        static_assert(std::is_nothrow_invocable_v<F&, int>);
        if (count <= 0) return;
        context = &fn;
        invoke = [](void* ptr, int i) noexcept { (*static_cast<F*>(ptr))(i); };
        execute(count);
    }
};
} // namespace fd3
