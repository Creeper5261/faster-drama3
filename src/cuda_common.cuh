#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <utility>
namespace fd3::gpu {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// One executable per session and captured segment. Release the stream
// from capture even when a host-side allocation or launch check fails.
class Graph {
    cudaGraphExec_t exec_{};
public:
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() { if (exec_) cudaGraphExecDestroy(exec_); }

    template<class Enqueue>
    void capture(cudaStream_t stream, Enqueue enqueue) {
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            enqueue();
            check(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t next{};
        auto status = cudaGraphInstantiate(&next, graph, 0);
        cudaGraphDestroy(graph);
        check(status);
        if (exec_) cudaGraphExecDestroy(exec_);
        exec_ = next;
    }

    void launch(cudaStream_t stream) const { check(cudaGraphLaunch(exec_, stream)); }
};

// Split GGUF Q8_0 into aligned values followed by the original FP16 scales.
// Block indices are offsets in the combined destination, not in src.
inline void copy_q8(unsigned char* dst, size_t elements, size_t first,
                    const unsigned char* src, size_t blocks) {
    for (size_t j = 0; j < blocks; ++j) {
        std::copy_n(src + 34*j + 2, 32, dst + 32*(first + j));
        std::copy_n(src + 34*j, 2, dst + elements + 2*(first + j));
    }
}
template<class T> class Device {
    T* data_ = nullptr;
public:
    explicit Device(size_t n = 0) {
        if (n) check(cudaMalloc(&data_, n * sizeof(T)));
    }
    ~Device() { if (data_) cudaFree(data_); }
    Device(Device&& o) noexcept : data_(std::exchange(o.data_, nullptr)) {}
    Device& operator=(Device&& o) noexcept {
        std::swap(data_, o.data_);
        return *this;
    }
    T* get() const { return data_; }
};
}
