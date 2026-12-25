#include "experts.hpp"
#include <cmath>
#include "expert_quant.hpp"

namespace fd3 {
namespace {
using namespace expert_quant;
#ifdef FD3_HOST_A8
constexpr bool use_int8 = true;
#else
constexpr bool use_int8 = false;
#endif

constexpr int fraction = FD3_HOST_Q3_PERCENT;
static_assert(fraction == 0 || fraction == 50 || fraction == 100);

// The odd-ID split is a scheduling control, not an importance estimate.
// Resolve once per 64 rows. Never split the OpenMP team by format.
template<class Fn>
inline void dispatch(const Byte* const* w, const Byte* packed, int id, Fn fn) {
    if constexpr (fraction != 0) {
        if (fraction == 100 || id%2) {
            auto p = packed + (fraction == 100 ? id : id/2)*3*q3_bytes;
            fn.template operator()<true>(p,p+q3_bytes,p+2*q3_bytes);
            return;
        }
    }
    if constexpr (fraction != 100) {
        size_t offset=id*blocks_per_matrix*144;
        fn.template operator()<false>(w[0]+offset,w[1]+offset,w[2]+offset);
    }
}

template<bool use_vnni, int blocks, bool three>
inline float dot(const Byte* p, const Block<use_int8>* x) {
#if defined(__GNUC__) && __GNUC__ >= 12
    if constexpr (use_vnni) return vnni<blocks,use_int8,three>(p,x);
#endif
    return avx2<blocks,use_int8,three>(p,x);
}

template<bool use_vnni>
void run(const Byte* const* weights, const Byte* bank, const float* input, const int* ids,
         const float* probs, float* residual) {
    Block<use_int8> x[8], packed[8][2];
    for (int i=0; i<8; ++i) pack(x[i], input+i*256);
    alignas(64) float outputs[8][2048], mid[8][512];
    #pragma omp parallel num_threads(8)
    {
        #pragma omp for schedule(dynamic,1)
        for (int k=0; k<8*8; ++k) {
            int e=k/8, start=k%8*64;
            dispatch(weights,bank,ids[e],[&]<bool q>(const Byte* gate,const Byte* up,const Byte*) {
                for (int j=start; j<start+64; ++j) {
                    size_t pos=j*8*(q ? 112 : 144);
                    float g=dot<use_vnni,8,q>(gate+pos,x);
                    mid[e][j]=(g/(1.f+std::exp(-g))) * dot<use_vnni,8,q>(up+pos,x);
                }
            });
        }
        #pragma omp for schedule(static)
        for (int k=0; k<16; ++k) pack(packed[k/2][k%2],mid[k/2]+(k%2)*256);
        #pragma omp for schedule(dynamic,1)
        for (int k=0; k<8*32; ++k) {
            int e=k/32, start=k%32*64;
            dispatch(weights,bank,ids[e],[&]<bool q>(const Byte*,const Byte*,const Byte* down) {
                for (int j=start; j<start+64; ++j)
                    outputs[e][j]=dot<use_vnni,2,q>(down+j*2*(q ? 112 : 144),packed[e]);
            });
        }
    }
    for (int k=0; k<8; ++k)
        for (int j=0; j<2048; ++j)
            residual[j] += probs[k]*outputs[k][j];
}
} // namespace

std::unique_ptr<Byte[]> Experts::prepare(const Byte* const* w) {
    if constexpr (fraction == 0) return {};
    constexpr int count = fraction*256/100;
    auto data = std::make_unique_for_overwrite<Byte[]>(count*3*q3_bytes);
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int i=0; i<count*3; ++i) {
        int id = fraction == 100 ? i/3 : 2*(i/3)+1;
        repack(data.get()+i*q3_bytes,w[i%3]+id*blocks_per_matrix*144);
    }
    return data;
}

void Experts::host(const Byte* const* weights, const Byte* bank, const float* input,
                   const int* ids, const float* probs, float* residual) {
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni"))
        return run<true>(weights,bank,input,ids,probs,residual);
#endif
    run<false>(weights,bank,input,ids,probs,residual);
}
} // namespace fd3
