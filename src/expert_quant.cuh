#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fd3::gpu {
// Same integer lanes as expert_quant::Block on the host. Four consecutive
// signed activations occupy two words of packed bytes, q = 128*high + low.
struct alignas(16) Activation {
    int high[64], low[64];
    float sums[8], scale;
};

template<bool interleave=false>
__device__ inline void pack_block(const float* src, Activation* dst, int b) {
    int t=threadIdx.x;
    auto x=reinterpret_cast<const float4*>(src)[b*64+t];
    float peak=fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
    for (int j=16;j;j/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,j));
    __shared__ float maxima[2];
    if (t%32==0) maxima[t/32]=peak;
    __syncthreads();
    peak=fmaxf(maxima[0],maxima[1]);
#ifdef FD3_HOST_A8
    constexpr float limit=127.f;
#else
    constexpr float limit=16383.f;
#endif
    float inv=peak>0 ? limit/peak : 0.f;
    if (!t) dst[b].scale=peak/limit;
    unsigned high=0, low=0;
    int sum=0;
    float values[]={x.x,x.y,x.z,x.w};
    #pragma unroll
    for (int i=0;i<4;++i) {
        int q=__float2int_rn(values[i]*inv);
        sum+=q;
        high|=(unsigned(q>>7)&255u)<<(i*8);
        low|=(unsigned(q)&127u)<<(i*8);
    }
    // Paired Q4_K projections read four groups per lane as one aligned
    // int4. Sums stay in group order, even for unpaired tail rows.
    int index=interleave ? (t/32)*32 + (t%8)*4 + (t/8)%4 : t;
    dst[b].high[index]=int(high);
    dst[b].low[index]=int(low);
    for (int j=4;j;j/=2) sum+=__shfl_xor_sync(0xffffffff,sum,j);
    if (t%8==0) dst[b].sums[t/8]=float(sum);
}

template<bool interleave=false>
__global__ void pack_activation(const float* src, Activation* dst, const int* slots) {
    int b=blockIdx.x;
    if (!slots || slots[b/2]>=0) pack_block<interleave>(src,dst,b);
}

// A half scale precedes every signed 32-byte group. Only two-byte
// alignment is guaranteed. Each warp quarter owns one group per step.
template<int blocks,bool paired=false>
__device__ float q8_row_dot(const unsigned char* p,const Activation* x,
                            const Activation* other=nullptr,float* second=nullptr) {
    int lane=threadIdx.x%32;
    float acc=0,acc2=0;
    #pragma unroll 2
    for (int i=0;i<blocks*2;++i) {
        auto group=reinterpret_cast<const unsigned short*>(p+(i*4+lane/8)*34);
        auto bytes=group+1+(lane%8)*2;
        int w=int(unsigned(bytes[0])|(unsigned(bytes[1])<<16));
        float d=__half2float(__ushort_as_half(group[0]));
        int at=(i%2)*32+lane;
        auto apply=[&](const Activation& a,float sum) {
            int v=128*__dp4a(w,a.high[at],0)+__dp4a(w,a.low[at],0);
            return __fmaf_rn(float(v),__fmul_rn(d,a.scale),sum);
        };
        acc=apply(x[i/2],acc);
        if constexpr (paired) acc2=apply(other[i/2],acc2);
    }
    for (int j=16;j;j/=2) {
        acc+=__shfl_xor_sync(0xffffffff,acc,j);
        if constexpr (paired) acc2+=__shfl_xor_sync(0xffffffff,acc2,j);
    }
    if constexpr (paired) *second=acc2;
    return acc;
}

// A warp or half warp per Q4_K row. Each octet handles 2 or 4 groups.
// Reunite integer partial products before conversion. Eight float lanes
// then perform exactly the AVX2 scale/min FMAs and 4,2,1 reduction.
template<int blocks,bool paired=false,bool q8=false,int lanes=32,bool interleave=false>
__device__ float row_dot(const unsigned char* p,const Activation* x,
                         const Activation* other=nullptr,float* second=nullptr) {
    if constexpr (q8) return q8_row_dot<blocks,paired>(p,x,other,second);
    static_assert(lanes==32 || (lanes==16 && !q8));
    constexpr int groups=64/lanes;
    constexpr int unroll=lanes==32 ? 2 : 1;
    int lane=threadIdx.x%lanes, col=lane%8;
    float acc=0,acc2=0;
    #pragma unroll unroll
    for (int i=0;i<blocks;++i,p+=144) {
        // Each Q4_K block starts with four aligned words. Extract all
        // scale/min selectors by register shifts, even for groups 4..7.
        uint4 header=*reinterpret_cast<const uint4*>(p);
        float2 dm=__half22float2(*reinterpret_cast<const half2*>(&header.x));
        unsigned upper_scale=(header.w&0x0f0f0f0fu)|((header.y>>2)&0x30303030u);
        unsigned upper_min=((header.w>>4)&0x0f0f0f0fu)|((header.z>>2)&0x30303030u);
        int minimum=((col<4 ? header.z : upper_min)>>(8*(col%4)))&63;
        int product=0,product2=0;
        // Load the four signed high words and four low words together.
        // The integer dot and the subsequent eight FP32 lanes are unchanged.
        static_assert(!interleave || (lanes==16 && !q8));
        int4 high{},low{},high2{},low2{};
        if constexpr (interleave) {
            high=reinterpret_cast<const int4*>(x[i].high)[lane];
            low=reinterpret_cast<const int4*>(x[i].low)[lane];
            if constexpr (paired) {
                high2=reinterpret_cast<const int4*>(other[i].high)[lane];
                low2=reinterpret_cast<const int4*>(other[i].low)[lane];
            }
        }
        #pragma unroll
        for (int j=0;j<groups;++j) {
            int g=lane/8*groups+j;
            unsigned w=reinterpret_cast<const unsigned*>(p+16)[g/2*8+col];
            int scale=((g<4 ? header.y : upper_scale)>>(8*(g%4)))&63;
            int v=int((w>>((j%2)*4))&0x0f0f0f0fu);
            auto component=[&](const int4& v) {
                return j==0 ? v.x : j==1 ? v.y : j==2 ? v.z : v.w;
            };
            auto dot=[&](const Activation& a,const int4& hi,const int4& lo) {
                int h=interleave ? component(hi) : a.high[g*8+col];
                int l=interleave ? component(lo) : a.low[g*8+col];
                return 128*__dp4a(v,h,0)+__dp4a(v,l,0);
            };
            product+=scale*dot(x[i],high,low);
            if constexpr (paired) product2+=scale*dot(other[i],high2,low2);
        }
        if constexpr (lanes==32) product+=__shfl_xor_sync(0xffffffff,product,16);
        product+=__shfl_xor_sync(0xffffffff,product,8);
        float offset=__fmul_rn(x[i].sums[col],float(minimum));
        acc=__fmaf_rn(float(product),__fmul_rn(dm.x,x[i].scale),acc);
        acc=__fmaf_rn(-offset,__fmul_rn(dm.y,x[i].scale),acc);
        if constexpr (paired) {
            if constexpr (lanes==32) product2+=__shfl_xor_sync(0xffffffff,product2,16);
            product2+=__shfl_xor_sync(0xffffffff,product2,8);
            float offset2=__fmul_rn(other[i].sums[col],float(minimum));
            acc2=__fmaf_rn(float(product2),__fmul_rn(dm.x,other[i].scale),acc2);
            acc2=__fmaf_rn(-offset2,__fmul_rn(dm.y,other[i].scale),acc2);
        }
    }
    for (int j=4;j;j/=2) acc+=__shfl_xor_sync(0xffffffff,acc,j);
    if constexpr (paired) {
        for (int j=4;j;j/=2) acc2+=__shfl_xor_sync(0xffffffff,acc2,j);
        *second=acc2;
    }
    return acc;
}
} // namespace fd3::gpu
