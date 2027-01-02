#include "expert_team.hpp"
#include <immintrin.h>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstdio>
#include <string_view>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fd3 {
namespace {
unsigned setting(const char* name, unsigned fallback, unsigned minimum=1) {
    const char* value=std::getenv(name);
    if (!value) return fallback;
    std::string_view s(value);
    unsigned n=0;
    auto end=value+s.size();
    auto result=std::from_chars(value,end,n);
    return result.ec==std::errc{} && result.ptr==end && n>=minimum ? n : fallback;
}

// Windows ideal processors are hints only. Leave the first physical core
// available for the owner. Never change the embedding application's affinity.
std::vector<unsigned> core_order() {
    std::vector<unsigned> order;
#ifdef _WIN32
    if (GetActiveProcessorGroupCount()!=1) return order;
    DWORD bytes=0;
    GetLogicalProcessorInformationEx(RelationProcessorCore,nullptr,&bytes);
    if (!bytes) return order;
    std::vector<unsigned char> buffer(bytes);
    auto info=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,info,&bytes)) return order;
    DWORD_PTR allowed, system;
    if (!GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system)) return order;
    std::vector<std::pair<unsigned,unsigned>> cores;
    for (DWORD offset=0; offset<bytes; offset+=info->Size) {
        info=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()+offset);
        const auto& core=info->Processor;
        auto mask=core.GroupMask[0].Mask & allowed;
        if (!mask) continue;
        unsigned index=0;
        while (!(mask & 1)) { ++index; mask>>=1; }
        cores.emplace_back(core.EfficiencyClass,index);
    }
    std::stable_sort(cores.begin(),cores.end(),[](auto a,auto b){return a.first>b.first;});
    for (size_t i=1;i<cores.size();++i) order.push_back(cores[i].second);
#endif
    return order;
}
} // namespace

ExpertSchedule ExpertSchedule::environment() {
    ExpertSchedule s;
    s.decode=setting("FD3_DECODE_THREADS",s.decode);
    s.prefill=setting("FD3_PREFILL_THREADS",s.prefill);
    s.spins=setting("FD3_SPINS",s.spins,0);
    s.adaptive=setting("FD3_ADAPTIVE_SPIN",0)==1;
    s.physical=setting("FD3_PHYSICAL_CORES",0)==1;
    s.high_qos=setting("FD3_HIGH_QOS",0)==1;
    s.fuse_pack=setting("FD3_FUSE_PACK",0)==1;
    if (setting("FD3_SCHEDULE_TRACE",0)==1)
        std::fprintf(stderr,"fd3 schedule decode=%u prefill=%u spins=%u adaptive=%d physical=%d fuse=%d qos=%d\n",
                     s.decode,s.prefill,s.spins,s.adaptive,s.physical,s.fuse_pack,s.high_qos);
    return s;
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
#ifdef _WIN32
    if (schedule.high_qos) {
        THREAD_POWER_THROTTLING_STATE power{THREAD_POWER_THROTTLING_CURRENT_VERSION,
                                            THREAD_POWER_THROTTLING_EXECUTION_SPEED,0};
        if (!SetThreadInformation(GetCurrentThread(),ThreadPowerThrottling,&power,sizeof power)
            && setting("FD3_SCHEDULE_TRACE",0)==1)
            std::fprintf(stderr,"fd3 worker QoS unavailable\n");
    }
#endif
    unsigned budget=schedule.spins;
    while (assist()) {
        // Bridge short gaps between adjacent CUDA layers, then park
        // while a session is idle, waiting for input or in prefill.
        unsigned i=0;
        while (i<budget && !available.load(std::memory_order_relaxed)) {
            _mm_pause();
            ++i;
        }
        // Shorten wasted waits, recover on a successful spin. Keep one
        // probe even after repeated misses unless spinning is disabled.
        if (schedule.adaptive && schedule.spins)
            budget=i==budget ? std::max(1u,budget/2)
                             : budget+std::min(budget,schedule.spins-budget);
        available.wait(0, std::memory_order_relaxed);
    }
}

void ExpertTeam::stop() noexcept {
    available.store(-1, std::memory_order_release);
    available.notify_all();
    for (auto& worker : workers) worker.join();
    workers.clear();
}

ExpertTeam::ExpertTeam(unsigned participants, ExpertSchedule config) : schedule(config) {
    resize(participants);
}

void ExpertTeam::resize(unsigned participants) {
    if (!participants) participants = 1;
    if (participants == size()) return;
    if (!workers.empty()) stop();
    available.store(0, std::memory_order_relaxed);
    workers.reserve(participants-1);
    try {
        auto order=schedule.physical ? core_order() : std::vector<unsigned>{};
        if (setting("FD3_SCHEDULE_TRACE",0)==1)
            std::fprintf(stderr,"fd3 team participants=%u preferred=%zu\n",participants,
                         std::min<size_t>(order.size(),participants-1));
        for (unsigned i=1; i<participants; ++i) {
#ifdef _WIN32
            if (i<=order.size()) {
                workers.emplace_back([this,core=order[i-1]] {
                    if (SetThreadIdealProcessor(GetCurrentThread(),core)==DWORD(-1)
                        && setting("FD3_SCHEDULE_TRACE",0)==1)
                        std::fprintf(stderr,"fd3 worker ideal processor unavailable\n");
                    worker();
                });
                continue;
            }
#endif
            workers.emplace_back([this] { worker(); });
        }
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
    while (unfinished.load(std::memory_order_acquire) != dropped) _mm_pause();
    return dropped;
}

void ExpertTeam::execute(int count) noexcept {
    unfinished.store(count, std::memory_order_relaxed);
    available.store(count, std::memory_order_release);
    available.notify_all();
    assist();
    while (unfinished.load(std::memory_order_acquire)) _mm_pause();
}
} // namespace fd3
