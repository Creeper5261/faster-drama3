#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>
namespace fd3::gpu {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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
