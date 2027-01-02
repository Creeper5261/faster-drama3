#pragma once
#include <atomic>
#include <thread>
#include <type_traits>
#include <vector>

namespace fd3 {
// Per-team settings. One participant is the owner, including with SMT.
struct ExpertSchedule {
    unsigned decode=12, prefill=18, spins=14000;
    bool adaptive=false, physical=false, fuse_pack=false, high_qos=false;
    static ExpertSchedule environment();
    unsigned participants(unsigned hardware, unsigned active, bool wide) const noexcept {
        unsigned budget=wide ? prefill : decode;
        unsigned total=hardware < budget ? hardware : budget;
        unsigned share=active ? total/active : total;
        return share ? share : 1;
    }
};

// One producer (the request thread), which also processes tiles. Other
// workers claim work only when available: a descheduled worker need not
// cross a barrier on each gate, activation pack and down projection.
class ExpertTeam {
    alignas(64) std::atomic<int> available{0};
    alignas(64) std::atomic<int> unfinished{0};
    alignas(64) void* context{};
    void (*invoke)(void*, int) noexcept{};
    std::vector<std::thread> workers;

    ExpertSchedule schedule;
    bool assist() noexcept;
    void worker() noexcept;
    void stop() noexcept;
    void execute(int count) noexcept;
    int join_optional(bool cancel) noexcept;

public:
    explicit ExpertTeam(unsigned participants, ExpertSchedule config=ExpertSchedule::environment());
    const ExpertSchedule& settings() const noexcept { return schedule; }
    void configure(ExpertSchedule config) {
        resize(1);
        schedule=config;
    }
    ~ExpertTeam();
    // Owner only, between jobs. One participant is the caller.
    void resize(unsigned participants);
    unsigned size() const noexcept { return unsigned(workers.size())+1; }

    enum class OnReady { cancel, drain };

    // The owner only waits for the real dependency. Workers may claim
    // optional jobs in the meantime. Check stop between bounded chunks.
    // On return all claimed jobs have released the stack-backed context.
    // Drain keeps the same lane assignment but lets all jobs finish.
    // Returns the number of jobs withdrawn before a worker claimed them.
    template<class Work, class Wait>
    int run_until(int count, Work work, Wait wait, OnReady action=OnReady::cancel) noexcept {
        static_assert(std::is_nothrow_invocable_v<Work&,int,const std::atomic<bool>&>);
        static_assert(std::is_nothrow_invocable_v<Wait&>);
        if (count <= 0 || workers.empty()) {
            wait();
            return count > 0 ? count : 0;
        }
        alignas(64) std::atomic<bool> stop_now{false};
        auto job = [&](int i) noexcept {
            work(count-1-i, static_cast<const std::atomic<bool>&>(stop_now));
        };
        context = &job;
        invoke = [](void* ptr, int i) noexcept { (*static_cast<decltype(job)*>(ptr))(i); };
        unfinished.store(count, std::memory_order_relaxed);
        available.store(count, std::memory_order_release);
        available.notify_all();
        wait();
        const bool cancel=action==OnReady::cancel;
        if(cancel) stop_now.store(true, std::memory_order_release);
        return join_optional(cancel);
    }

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
