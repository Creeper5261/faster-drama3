#pragma once
#include "model.hpp"

namespace fd3 {
// Single-stream executor. The mapped model must outlive this object.
// CPU and GPU always consume the eight selected IDs in router order.
class Experts {
public:
    Experts(const Model&, int cpu_layers, int slots);
    ~Experts();
    static size_t budget(const Model&, int cpu_layers, int slots);
    void add(int layer, const float* input, const int* ids, const float* probs, float* residual);
    void report(std::ostream&) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    static std::unique_ptr<unsigned char[]> prepare(const unsigned char* const*);
    static void host(const unsigned char* const* weights, const unsigned char* bank, const float* input,
                     const int* ids, const float* probs, float* residual);
};
} // namespace fd3
