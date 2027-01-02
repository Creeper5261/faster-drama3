#pragma once
#include "cuda_common.cuh"
#include <cstdlib>
#include <charconv>
#include <cstring>

namespace fd3::gpu {
inline int audio_device() {
    const char* s=std::getenv("FD3_AUDIO_GPU");
    if (!s) return -1;
    int id=-1;
    auto end=s+std::strlen(s);
    auto result=std::from_chars(s,end,id);
    if (id<0 || result.ptr!=end || result.ec!=std::errc{})
        throw std::invalid_argument("invalid FD3_AUDIO_GPU");
    return id;
}

// The stream, captured graph and its allocations belong to the same CUDA
// context. Audio work may arrive on the caller, DAC or residual-book thread.
class AudioScope {
    int previous=-1;
public:
    explicit AudioScope(int device) {
        if (device<0) return;
        int current;
        check(cudaGetDevice(&current));
        if (device==current) return;
        check(cudaSetDevice(device));
        previous=current;
    }
    ~AudioScope() { if (previous>=0) cudaSetDevice(previous); }
    AudioScope(const AudioScope&)=delete;
    AudioScope& operator=(const AudioScope&)=delete;
};

// A CUDA context can already be in an error state during unwinding.
// Best-effort cleanup must never throw across a C ABI destructor.
template<class T>
void release_audio(int device,T& impl) noexcept {
    int old=-1;
    bool changed=device>=0 && cudaGetDevice(&old)==cudaSuccess && old!=device &&
                 cudaSetDevice(device)==cudaSuccess;
    impl.reset();
    if (changed) cudaSetDevice(old);
}
}
