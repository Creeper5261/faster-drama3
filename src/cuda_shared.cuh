#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fd3::gpu {
// Same Q8_0 projection layout, lane order and final XOR tree as Matrix::run.
// Gate and up share the input tile. There is no activation requantization.
template<int cols, int rows, bool pair>
__device__ float shared_row(const unsigned char* bytes, const float* x, int row) {
    const auto* w=reinterpret_cast<const char4*>(bytes);
    const auto* scale=reinterpret_cast<const half*>(bytes+cols*rows);
    constexpr int n=cols/4;
    float g=0, u=0;
    #pragma unroll 4
    for (int j=threadIdx.x%32;j<n;j+=32) {
        float4 b=reinterpret_cast<const float4*>(x)[j];
        auto accumulate=[&](float acc,int idx) {
            char4 a=w[idx];
            float d=__half2float(scale[idx/8]);
            return acc+(a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w)*d;
        };
        g=accumulate(g,row*n+j);
        if constexpr (pair) u=accumulate(u,(row+rows/2)*n+j);
    }
    for (int i=16;i;i/=2) {
        g+=__shfl_xor_sync(0xffffffff,g,i);
        if constexpr (pair) u+=__shfl_xor_sync(0xffffffff,u,i);
    }
    if constexpr (pair) return g*((1.f/(1.f+__expf(-g)))*u);
    return g;
}
}
