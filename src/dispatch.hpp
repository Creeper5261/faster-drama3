#pragma once
#include <algorithm>
#include <cstdint>
#include "../include/fd3.h"

namespace fd3 {
// Freeze the decision before launching a layer graph. Both processors
// admit the first cap resident ranks in the router's original order.
struct Dispatch {
    int cap, min_misses;
};

struct DispatchWire {
    Dispatch plan;
    unsigned mask;
    int read;
};

// One feedback loop per lane. Host time is normalized by the number
// of cold ranks; join is the exposed GPU tail, not total GPU time.
struct DispatchPolicy {
    double host_us=46, join_us=8;

    void observe(int cold, double host_ms, double join_ms) {
        // Limit the effect of page faults, tracing and preemption.
        if (cold) host_us+=(std::min(150.,host_ms*1000/cold)-host_us)/32;
        join_us+=(std::min(200.,join_ms*1000)-join_us)/16;
    }
    Dispatch plan(uint32_t flags, bool audio) const {
        // Leave normal routes intact. Shed only when the decoder is
        // working or the exposed join is expensive and CPU has slack.
        bool slow_host=host_us>65;
        bool busy=audio || join_us>24;
        int cap=slow_host || !busy ? 8 : join_us>24 ? 4 : 5;
        // Require more CPU slack for the optional dense L2 read
        // when an audio packet or an exposed GPU tail is outstanding.
        int misses=busy ? 5 : slow_host ? 3 : 4;
        return {flags & FD3_BALANCE ? cap : 8, flags & FD3_GUARD_L2 ? misses : 4};
    }
};
} // namespace fd3
