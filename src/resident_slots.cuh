#pragma once
#include <cuda_runtime.h>
#include "dispatch.hpp"

namespace fd3::gpu {
// Resolve the eight resident offsets from the same FP32 scores the
// host receives. Equal scores prefer the larger ID on both processors.
// The capture keeps the table address fixed across calibration.
template<bool feedback=false>
static __global__ void resident_slots(const float* logits,const int* table,int* slots,
                                      const Dispatch* plan=nullptr,DispatchWire* wire=nullptr,int* read=nullptr) {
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
        for (int j=16;j;j/=2) {
            float other=__shfl_xor_sync(full,peak,j);
            int peer=__shfl_xor_sync(full,id,j);
            if (other>peak || (other==peak && peer>id)) { peak=other; id=peer; }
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

} // namespace fd3::gpu
