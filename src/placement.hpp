#pragma once
#include <cstdint>
#include <optional>

namespace fd3 {
using Bytes = std::uint64_t;

enum class Memory { discrete, unified };

// Available after fixed tensors, state, scratch, staging and safety margins.
// On unified devices host is the shared budget and device is a binding limit.
struct Budget {
    Memory memory;
    Bytes host;
    Bytes device;
};

// Frozen, calibrated subset on every layer. Routes outside this pool
// continue to use the complete host bank. "slots" is the mean per layer.
struct FrozenPool {
    unsigned slots;
    Bytes total;
};

std::optional<FrozenPool> fit_pool(Bytes limit, unsigned sessions, Bytes fixed,
                                   Bytes sibling, Bytes first, Bytes increment);

struct Placement {
    unsigned cpu_layers;
    unsigned slots_per_gpu_layer;
    Bytes host_bytes;
    Bytes device_bytes;
    bool needs_storage;
};

// One uniform routed bank. Misses fetch the exact selected experts.
// Callers compare feasible candidates by measured latency, not capacity.
std::optional<Placement> evaluate(Budget budget, Bytes expert_bytes,
                                  unsigned cpu_layers);
}
