#pragma once
#include "model.hpp"

namespace fd3 {
// The returned expert-major pointers stay pinned until the next acquire.
// Only the dispatcher owns this cache. CPU workers borrow immutable rows.
class SsdCache {
public:
    static std::unique_ptr<SsdCache> open(const Model&, bool supported);
    ~SsdCache();
    const unsigned char* const* acquire(int layer, const int* ids, int count,
                                      const int* resident, unsigned mask, bool decode);
    void device_residency(const int* slots);
    void hint(int layer, const float* input, const int* resident);
    void report(std::ostream&) const;
private:
    struct State;
    explicit SsdCache(std::unique_ptr<State>);
    std::unique_ptr<State> state;
};
}
