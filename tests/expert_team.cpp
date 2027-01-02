#include "expert_team.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

static void cancellation() {
    fd3::ExpertTeam team(1);
    int waits=0;
    std::atomic<int> called{0};
    auto noop=[&](int,const std::atomic<bool>&) noexcept { ++called; };
    auto wait=[&]() noexcept { ++waits; };
    if(team.run_until(7,noop,wait)!=7 || team.run_until(0,noop,wait)!=0 || called || waits!=2)
        throw std::runtime_error("owner ran speculative work or missed the wait");

    team.resize(4);
    using Clock=std::chrono::steady_clock;
    auto deadline=Clock::now()+std::chrono::seconds(3);
    std::atomic<int> acknowledged{0};
    std::atomic<bool> first{false};
    int dropped=team.run_until(32,[&](int rank,const std::atomic<bool>& stopped) noexcept {
        if(!rank) first=true;
        ++called;
        while(!stopped.load(std::memory_order_acquire)) std::this_thread::yield();
        ++acknowledged;
    },[&]() noexcept {
        while(!first && Clock::now()<deadline) std::this_thread::yield();
    });
    if(!first || called!=acknowledged || dropped+called!=32)
        throw std::runtime_error("job escaped cancellation");

    called=0;
    std::atomic<bool> interrupted{false};
    int drains=team.run_until(256,[&](int,const std::atomic<bool>& stopped) noexcept {
        if(stopped.load(std::memory_order_acquire)) interrupted=true;
        ++called;
    },[]() noexcept {},fd3::ExpertTeam::OnReady::drain);
    if(drains || called!=256 || interrupted)
        throw std::runtime_error("drain withdrew background work");

    for(int pass=0;pass<3000;++pass) {
        called=0;
        int size=pass%29+1;
        int skipped=team.run_until(size,noop,wait);
        std::atomic<int> total{0};
        team.run(17,[&](int i) noexcept { total+=i; });
        if(called+skipped!=size || total!=136 || waits!=pass+3)
            throw std::runtime_error("stale claim after immediate cancellation");
        if(pass%300==0) team.resize(1+pass/300%6);
    }
}

// Reuse stack-backed jobs of different lengths, including one tile and
// no tiles, without requiring the operating system to wake every worker.
int main() {
    fd3::ExpertSchedule cfg;
    if (cfg.participants(20,1,false)!=12 || cfg.participants(20,1,true)!=18 ||
        cfg.participants(8,2,false)!=4 || cfg.participants(0,0,true)!=1 ||
        cfg.participants(4,8,false)!=1)
        throw std::runtime_error("invalid default expert budget");
    cfg.decode=7;
    cfg.prefill=5;
    if (cfg.participants(20,2,false)!=3 || cfg.participants(20,2,true)!=2)
        throw std::runtime_error("invalid custom expert budget");
    for (unsigned spins : {0u, 1u, 16u, 14000u}) {
        cfg.spins=spins;
        cfg.adaptive=true;
        cfg.physical=true;
        fd3::ExpertTeam tuned(4,cfg);
        for (int pass=0;pass<1000;++pass) {
            std::atomic<int> n=0;
            tuned.run(pass%31,[&](int) noexcept { ++n; });
            if (n!=pass%31) throw std::runtime_error("adaptive worker lost tiles");
        }
    }
    cancellation();
    for (unsigned n : {1u, 2u, 8u}) {
        fd3::ExpertTeam team(n);
        std::array<std::atomic<int>, 129> counts{};
        std::array<int, 129> expected{};
        for (int pass=0; pass<1000; ++pass) {
            if (pass == 250) team.resize(0);
            if (pass == 500) team.resize(3);
            if (pass == 750) team.resize(n);
            const unsigned want = pass < 250 || pass >= 750 ? n : (pass < 500 ? 1u : 3u);
            if (team.size() != want) throw std::runtime_error("incorrect worker count");
            const int size = (pass * 17) % 130;
            if (pass == 200) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            team.run(size, [&](int i) noexcept {
                counts[i].fetch_add(pass+1, std::memory_order_relaxed);
            });
            for (int i=0; i<129; ++i) {
                if (i < size) expected[i] += pass+1;
                if (counts[i].load(std::memory_order_relaxed) != expected[i])
                    throw std::runtime_error("missing, late or duplicated expert tile");
            }
        }
    }
}
