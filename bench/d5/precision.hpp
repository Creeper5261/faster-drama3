#pragma once
#include "expert_math.hpp"
#include "expert_quant.hpp"
#include "expert_team.hpp"

// Matched Q4_K projections. The only difference between the four activation
// policies is whether each production A15 pack is inserted and reconstructed.
namespace fd3::lab {
using expert_quant::Byte;
enum class Math { native, both, input, middle, fp, tree, fold, both_tree, both_fold, native_fold };
inline Math math=Math::native;

inline bool native_dot() { return math==Math::native || math==Math::native_fold; }

// Keep the eight FMA terms in the same order. Only the shared contribution
// moves. This deliberately tests roundoff, independently of projection type.
template<class Lookup>
inline void shared_last(Lookup row,const float* probs,float* residual) {
    alignas(64) float sum[2048]{};
    for(int k=0;k<8;++k) {
        const float* values=row(k);
        for(int j=0;j<2048;++j)
            sum[j]=std::fma(probs[k],values[j],sum[j]);
    }
    for(int j=0;j<2048;++j) residual[j]+=sum[j];
}

inline void round_trip(const float* src,float* dst) {
    expert_quant::Block<false> q;
    expert_quant::pack(q,src);
    for (int g=0;g<8;++g) {
        alignas(32) int8_t hi[32], lo[32];
        std::memcpy(hi,&q.groups[g],32);
        std::memcpy(lo,&q.low[g],32);
        for(int i=0;i<32;++i)
            dst[g*32+i]=(128*int(hi[i])+int(lo[i]))*q.scale;
    }
}

template<int blocks, bool tree>
inline float project(const Byte* p,const float* input) {
    __m256 acc[4]{};
    for(int b=0;b<blocks;++b,p+=144) {
        uint16_t scale,minimum;
        std::memcpy(&scale,p,2);
        std::memcpy(&minimum,p+2,2);
        float d=_cvtsh_ss(scale), m=_cvtsh_ss(minimum);
        for(int g=0;g<8;++g) {
            int s=g<4 ? (p[4+g]&63) : (p[8+g]&15)+((p[g]>>6)<<4);
            int z=g<4 ? (p[8+g]&63) : (p[8+g]>>4)+((p[4+g]>>6)<<4);
            auto ds=_mm256_set1_ps(d*s), dm=_mm256_set1_ps(m*z);
            for(int j=0;j<4;++j) {
                auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p+16+g/2*32+j*8));
                if(g%2) bytes=_mm_srli_epi16(bytes,4);
                auto vals=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(bytes,_mm_set1_epi8(15))));
                auto w=_mm256_fmsub_ps(vals,ds,dm);
                acc[j]=_mm256_fmadd_ps(w,_mm256_loadu_ps(input+b*256+g*32+j*8),acc[j]);
            }
        }
    }
    // Same 32 lane sums and FMAs. Change only the last two addition levels.
    constexpr int k=tree ? 1 : 2;
    return expert_quant::reduce(_mm256_add_ps(_mm256_add_ps(acc[0],acc[k]),
                                             _mm256_add_ps(acc[3-k],acc[3])));
}

template<bool tree>
void floating(ExpertTeam& team,const Byte* const* w,const float* input,const int* ids,
              const float* probs,float* residual) {
    alignas(64) float x[2048], mid[8][512], out[8][2048];
    bool both=math==Math::both || math==Math::both_tree || math==Math::both_fold;
    if(both || math==Math::input) {
        for(int j=0;j<2048;j+=256) round_trip(input+j,x+j);
        input=x;
    }
    constexpr size_t bytes=expert_quant::blocks_per_matrix*144;
    team.run(8*16,[&](int tile) noexcept {
        int k=tile/16, start=(tile%16)*32;
        for(int j=start;j<start+32;++j) {
            size_t offset=bytes*ids[k]+j*8*144;
            float gate=project<8,tree>(w[0]+offset,input);
            mid[k][j]=expert_activation(gate,project<8,tree>(w[1]+offset,input));
        }
    });
    if(both || math==Math::middle) {
        team.run(16,[&](int tile) noexcept {
            auto a=mid[tile/2]+tile%2*256;
            round_trip(a,a);
        });
    }
    team.run(8*16,[&](int tile) noexcept {
        int k=tile/16, start=(tile%16)*128;
        for(int j=start;j<start+128;++j)
            out[k][j]=project<2,tree>(w[2]+bytes*ids[k]+j*2*144,mid[k]);
    });
    if(math==Math::fold || math==Math::both_fold) {
        shared_last([&](int k){ return out[k]; },probs,residual);
    } else {
        for(int k=0;k<8;++k) for(int j=0;j<2048;++j)
            residual[j]=std::fma(probs[k],out[k][j],residual[j]);
    }
}

inline void expert(ExpertTeam& team,const Byte* const* w,const float* input,const int* ids,
                   const float* probs,float* residual) {
    auto execute=(math==Math::tree || math==Math::both_tree) ? floating<true> : floating<false>;
    execute(team,w,input,ids,probs,residual);
}
}
