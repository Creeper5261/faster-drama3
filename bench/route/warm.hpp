#pragma once
#include "expert_team.hpp"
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
} // namespace fd3::routing
