#pragma once
#include "model.hpp"

struct CUstream_st;
namespace fd3 {
// Single-stream executor. The mapped model must outlive this object.
// CPU and GPU always consume the eight selected IDs in router order.
class Experts {
public:
    Experts(const Model&, int cpu_layers, int slots, bool adaptive);
    ~Experts();
    static size_t budget(const Model&, int cpu_layers, int slots);
    void add(int layer, const float* input, const int* ids, const float* probs, float* residual,
             const float* device_input=nullptr, CUstream_st* upstream=nullptr);
    void freeze_hot();
    void batch(int layer, int count, const float* inputs, const int* ids, const float* probs,
               float* residuals, const float* device_inputs);
    void report(std::ostream&) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    static std::unique_ptr<unsigned char[]> prepare(const unsigned char* const*);
    static void host_batch(const unsigned char* const* weights, int count, const float* inputs,
                           const int* ids, const float* probs, float* residuals,
                           float* partial=nullptr, const int* slots=nullptr);
    static void merge_misses(const float* outputs,const float* probs,float* residual);
    static void host_split(const unsigned char* const* weights, const float* input, const int* ids,
                           unsigned mask, float* outputs);
    static void host(const unsigned char* const* weights, const unsigned char* bank, const float* input,
                     const int* ids, const float* probs, float* residual);
};
} // namespace fd3
