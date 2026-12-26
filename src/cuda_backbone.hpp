#pragma once
#include "model.hpp"

namespace fd3 {
class CudaBackbone {
public:
    static size_t budget(const Model&, size_t positions);
    CudaBackbone(const Model&, size_t positions, int cpu_layers, int slots, bool adaptive, bool prefetch);
    CudaBackbone(CudaBackbone& source, ShareWeights);
    ~CudaBackbone();
    void reset(std::ostream*);
    void save_prefix();
    void restore_prefix();
    std::vector<Vec> prefill(std::span<const Vec> inputs, bool use_hot=true);
    Vec step(Vec);
    void report(std::ostream&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
