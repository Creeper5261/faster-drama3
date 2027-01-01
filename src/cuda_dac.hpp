#pragma once
#include "model.hpp"

namespace fd3 {
class CudaDac {
public:
    explicit CudaDac(const Model&);
    CudaDac(CudaDac& source, ShareWeights);
    ~CudaDac();
    void reset();
    static size_t budget(const Model&, size_t positions);
    Vec decode(const std::vector<Codes>&);
private:
    int device_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
