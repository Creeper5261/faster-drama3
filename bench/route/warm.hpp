#pragma once
#include "expert_team.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fd3::routing {
// Read gate and up, never down. All addresses are in the immutable Q4_K
// mapping. The decoder still reads its eight real experts in router order.
constexpr int projection=512*8*144;
inline void warm(ExpertTeam& team, const unsigned char* const* weights,
                 const uint8_t* ids, int count) {
    team.run(36*count, [&](int task) noexcept {
        int index=task/18;
        const volatile unsigned char* block=weights[index%2]+ids[index/2]*projection+
                                             (task%18)*32768;
        for (int b=0;b<32768;b+=64) (void)block[b];
    });
}
// Each stripe processes gate and up together, in confidence order.
// Outstanding work after cancellation is at most one 4 KiB stripe per
// claimed lane. OS preemption can still extend the observed join time.
inline constexpr int half_stripe=2048;
inline constexpr int stripes=projection/half_stripe;
static_assert(projection%half_stripe==0);
struct Traffic {
    uint16_t touched[4]{};
    uint16_t lanes=0, dropped=0;
};
static_assert(sizeof(Traffic)==12);

template<class Wait>
Traffic opportunistic(ExpertTeam& team,const unsigned char* const* weights,
                      const uint8_t* ids,int count,int requested,Wait wait,
                      ExpertTeam::OnReady action) noexcept {
    struct alignas(64) Progress { int done; };
    constexpr int limit=8;
    Progress progress[limit]{};
    const int lanes=std::clamp(requested,0,std::min(limit,int(team.size())-1));
    Traffic result;
    result.lanes=uint16_t(lanes);
    result.dropped=uint16_t(team.run_until(lanes,[&](int lane,const std::atomic<bool>& stop) noexcept {
        int done=0;
        for(int stripe=lane;stripe<count*stripes;stripe+=lanes) {
            if(stop.load(std::memory_order_acquire)) break;
            const int base=ids[stripe/stripes]*projection+(stripe%stripes)*half_stripe;
            const volatile unsigned char* g=weights[0]+base;
            const volatile unsigned char* u=weights[1]+base;
            for(int off=0;off<half_stripe;off+=64) {
                (void)g[off];
                (void)u[off];
            }
            ++done;
        }
        progress[lane].done=done;
    },wait,action));
    // Collect once after joining. No shared counter on the read path.
    for(int lane=0;lane<lanes;++lane) {
        const int n=progress[lane].done;
        for(int rank=0;rank<count;++rank) {
            int before=(rank*stripes+lanes-1-lane)/lanes;
            int end=((rank+1)*stripes+lanes-1-lane)/lanes;
            result.touched[rank]+=uint16_t(std::clamp(n-before,0,end-before));
        }
    }
    return result;
}
} // namespace fd3::routing
