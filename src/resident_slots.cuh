#pragma once
#include <cuda_runtime.h>
#include "dispatch.hpp"
#include "expert_math.hpp"

namespace fd3::gpu {
// Resolve the eight resident offsets from the same FP32 scores the
// host receives. Equal scores prefer the larger ID on both processors.
// The capture keeps the table address fixed across calibration.
template<bool feedback=false,bool resident=false>
static __device__ void select_slots(const float* logits,const int* table,int* slots,
                                      const Dispatch* plan=nullptr,DispatchWire* wire=nullptr,int* read=nullptr,
                                      float* probs=nullptr) {
    static_assert(!resident || !feedback);
    if constexpr (resident) {
        logits+=blockIdx.x*256;
        slots+=blockIdx.x*8;
        probs+=blockIdx.x*8;
    }
    unsigned mask=0;
    int remaining=8;
    if constexpr (feedback) {
        if (!threadIdx.x) remaining=plan->cap;
    }
    constexpr unsigned full=0xffffffffu;
    int lane=threadIdx.x;
    float scores[8];
    #pragma unroll
    for (int j=0;j<8;++j) scores[j]=logits[j*32+lane];
    float selected=0.f;
    bool valid=true;
    if constexpr (resident) {
        #pragma unroll
        for (int j=0;j<8;++j) valid &= isfinite(scores[j]);
        valid=__all_sync(full,valid);
    }
    for (int rank=0;rank<8;++rank) {
        float peak=-INFINITY;
        int id=-1;
        #pragma unroll
        for (int j=0;j<8;++j) {
            if (scores[j]>=peak) {
                peak=scores[j];
                id=j*32+lane;
            }
        }
#if __CUDA_ARCH__ >= 800
        // Warp integer reductions replace five rounds of score/ID shuffles.
        // Collapse both signs of zero before resolving ties by larger ID.
        unsigned bits=peak==0.f ? 0u : __float_as_uint(peak);
        unsigned key=(bits>>31) ? ~bits : bits^0x80000000u;
        unsigned winner=__reduce_max_sync(full,key);
        id=__reduce_max_sync(full,key==winner ? id : -1);
        if constexpr (resident) peak=__shfl_sync(full,peak,id&31);
#else
        for (int j=16;j;j/=2) {
            float other=__shfl_xor_sync(full,peak,j);
            int peer=__shfl_xor_sync(full,id,j);
            if (other>peak || (other==peak && peer>id)) { peak=other; id=peer; }
        }
#endif
        if constexpr (resident) {
            if (lane==rank) selected=peak;
        }
        if (!lane) {
            int slot=id<0 ? -1 : table[id];
            if constexpr (feedback) {
                if (slot>=0 && remaining==0) slot=-1;
                if (slot>=0) { --remaining; mask|=1u<<rank; }
            }
            slots[rank]=slot;
        }
        #pragma unroll
        for (int j=0;j<8;++j) if (j*32+lane==id) scores[j]=-INFINITY;
    }
    if constexpr (resident) {
        // Match route_top8. Keep all eight additions in rank order.
        float best=__shfl_sync(full,selected,0);
        float p=lane<8 ? rounded_exp(selected-best) : 0.f;
        float total=0.f;
        #pragma unroll
        for (int j=0;j<8;++j) total=__fadd_rn(total,__shfl_sync(full,p,j));
        if (lane<8) probs[lane]=valid ? __fdiv_rn(p,total) : __int_as_float(0x7fc00000);
    }
    if constexpr (feedback) {
        if (!lane) {
            wire->mask=mask;
            // Write the predicate to device memory so lookahead blocks
            // never fetch policy state from host memory individually.
            int enabled=read && 8-__popc(mask)>=plan->min_misses;
            if (read) *read=enabled;
            wire->read=enabled;
        }
    }
}

template<bool feedback=false,bool resident=false>
static __global__ void resident_slots(const float* logits,const int* table,int* slots,
                                      const Dispatch* plan=nullptr,DispatchWire* wire=nullptr,int* read=nullptr,
                                      float* probs=nullptr) {
    select_slots<feedback,resident>(logits,table,slots,plan,wire,read,probs);
}
} // namespace fd3::gpu
