#pragma once
#include "model.hpp"

namespace fd3 {
class CudaBackbone {
public:
    static size_t budget(const Model&, size_t positions);
    CudaBackbone(const Model&, size_t positions, int cpu_layers, int slots);
    ~CudaBackbone();
    void reset(std::ostream*);
    Vec step(Vec);
    void report(std::ostream&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
