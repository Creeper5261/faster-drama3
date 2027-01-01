#pragma once
#include "model.hpp"

namespace fd3 {
// One optional, model-local workspace for short WAV references.
class CudaReference {
public:
    static constexpr int max_frames=192;
    // Includes three time-major scratch buffers and up to 960 MiB of
    // expanded encoder weights, with 32 MiB for allocator granularity.
    static constexpr size_t reservation=size_t(1280)<<20;
    // Stream one tensor at a time through idle per-lane memory.
    static constexpr size_t stream_floats=77u*1024*1024/sizeof(float);
    static std::vector<Codes> encode_streamed(const Model&,std::span<const float>,
                                              std::span<float> scratch);
    explicit CudaReference(const Model&);
    ~CudaReference();
    std::vector<Codes> encode(std::span<const float>);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
