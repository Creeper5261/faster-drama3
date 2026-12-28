#pragma once
#include <algorithm>
#include <cstddef>

namespace fd3 {
// No access to the client's device clock. Estimate continuous consumption
// starting 200 ms after the first successful PCM delivery. Never hide a
// missed deadline by resetting the clock, sleeping or padding the output.
class Playback {
    static constexpr double frame_ms = 2048000./44100.;
    double first = -1, last = -1, period = frame_ms, jitter = 0;
    size_t delivered = 0;
public:
    void deliver(double now, size_t samples) {
        if (first < 0) first = now;
        delivered += samples;
    }
    double credit(double now) const {
        return first < 0 ? 0 : first + 200 + delivered/44.1 - now;
    }
    // Account for an outstanding async DAC packet. Its duration only
    // becomes usable after the previous job is expected to complete.
    size_t target(double now, size_t pending, size_t inflight) {
        if (last >= 0) {
            double sample = now-last;
            double error = std::max(0., sample-period);
            jitter += (error-jitter)/8;
            period += (sample-period)/8;
        }
        last = now;
        if (first < 0) return 1;
        const double margin = period + 2*jitter;
        double available = credit(now);
        if (inflight && available > margin) available += inflight*frame_ms;
        for (size_t n : {8u, 4u, 2u}) {
            // Reserve a step for submission and polling. If the selected
            // chunk shrinks below pending, the caller flushes immediately.
            if (n >= pending && available >= (n-pending+1)*margin) return n;
        }
        return 1;
    }
};
} // namespace fd3
