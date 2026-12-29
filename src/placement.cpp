#include "placement.hpp"
#include <algorithm>
#include <limits>

namespace fd3 {
std::optional<FrozenPool> PoolCost::fit(Bytes limit, unsigned sessions) const {
    if (!sessions || !increment || !first || fixed > limit) return std::nullopt;
    if (sibling && sessions-1 > (limit-fixed)/sibling) return std::nullopt;
    const Bytes required=fixed+(sessions-1)*sibling;
    if (first > limit-required) return FrozenPool{0,required};
    const unsigned more=unsigned(std::min<Bytes>(255,(limit-required-first)/increment));
    return FrozenPool{more+1,required+first+more*increment};
}

std::optional<FrozenPool> PoolCost::retry(Bytes previous, unsigned sessions, Bytes deficit) const {
    // Start with the estimate of what was actually placed, not the user's
    // ceiling (which may be unbounded). Keep one more slot step for jitter
    // when this still leaves a resident bank. Never eat the driver reserve.
    if (!deficit || deficit > previous) return std::nullopt;
    auto next = fit(previous - deficit, sessions);
    if (next && !next->slots && requires_bank) return std::nullopt;
    if (next && next->slots > 1)
        return FrozenPool{next->slots - 1, next->total - increment};
    return next;
}

std::optional<Placement> evaluate(Budget budget, Bytes expert_bytes,
                                  unsigned cpu_layers) {
    constexpr unsigned layers = 40, experts = 256, active = 8;
    constexpr unsigned count = layers * experts;
    if (cpu_layers > layers || !expert_bytes ||
        expert_bytes > std::numeric_limits<Bytes>::max() / count)
        return std::nullopt;

    const auto gpu_layers = layers - cpu_layers;
    const bool unified = budget.memory == Memory::unified;
    const auto limit = unified ? std::min(budget.host, budget.device) : budget.device;
    const auto slots = gpu_layers ? static_cast<unsigned>(std::min<Bytes>(
        experts, limit / expert_bytes / gpu_layers)) : 0u;
    if (gpu_layers && slots < active)
        return std::nullopt;

    const auto device = expert_bytes * gpu_layers * slots;
    // An evictable discrete cache needs backing for the entire GPU bank.
    // Unified slots alias host pages. Fully resident discrete layers need no mirror.
    const auto bank = expert_bytes * count;
    const auto required = !unified && slots == experts ? bank - device : bank;
    const auto host = std::min(required, budget.host / expert_bytes * expert_bytes);
    return Placement{cpu_layers, slots, host, device, host < required};
}
}
