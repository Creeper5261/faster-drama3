#pragma once
#include "session.hpp"
#include <mutex>
namespace fd3 {
// One bounded stream per model handle. CPU-only builds keep the same public ABI.
struct Hybrid {
    struct State;
    std::unique_ptr<State> state;
    int cpu, slots;
    size_t mib;
    std::mutex lock;
    Hybrid(int prefix, int capacity, size_t budget);
    ~Hybrid();
    Finish run(const Model&, const Request&, const Sink&, std::ostream*);
};
}
