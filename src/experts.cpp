#include "experts.hpp"
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace fd3 {
namespace {
using Byte = unsigned char;
#ifdef FD3_HOST_A8
constexpr bool use_int8 = true;
#else
constexpr bool use_int8 = false;
#endif

template<bool narrow>
struct alignas(32) Block {
    __m256i groups[8];
    __m256i low[narrow ? 1 : 8];
    __m256 sums;
    float scale;
};

float reduce(__m256 a) {
    auto v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v,v,1)));
}

// INT8 uses one signed byte per value. The reference path uses
// signed 15-bit activations. Splitting q as 128*upper + lower permits two
// exact AVX2 byte dot products without the error of an 8-bit activation.
template<bool narrow>
void pack(Block<narrow>& block, const float* x) {
    __m256 peak = _mm256_setzero_ps();
    for (int j = 0; j < 256; j += 8)
        peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.f), _mm256_loadu_ps(x+j)));
    auto v = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak,1));
    v = _mm_max_ps(v, _mm_movehl_ps(v,v));
    float a = _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v,v,1)));
    constexpr float limit = narrow ? 127.f : 16383.f;
    block.scale = a/limit;
    auto inv = _mm256_set1_ps(a > 0 ? limit/a : 0.f);
    alignas(32) float sums[8];
    for (int j = 0; j < 8; ++j, x += 32) {
        auto load = [&](int i) {
            return _mm256_cvtps_epi32(_mm256_mul_ps(inv, _mm256_loadu_ps(x+i)));
        };
        auto q0=load(0), q1=load(8), q2=load(16), q3=load(24);
        sums[j] = reduce(_mm256_cvtepi32_ps(_mm256_add_epi32(
            _mm256_add_epi32(q0,q1), _mm256_add_epi32(q2,q3))));
        auto combine = [](__m256i a,__m256i b,__m256i c,__m256i d) {
            auto q = _mm256_packs_epi16(_mm256_packs_epi32(a,b),_mm256_packs_epi32(c,d));
            return _mm256_permutevar8x32_epi32(q,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
        };
        if constexpr (narrow) {
            block.groups[j] = combine(q0,q1,q2,q3);
        } else {
            auto upper = [](__m256i v) { return _mm256_srai_epi32(v,7); };
            auto lower = [](__m256i v) { return _mm256_and_si256(v,_mm256_set1_epi32(127)); };
            block.groups[j] = combine(upper(q0),upper(q1),upper(q2),upper(q3));
            block.low[j] = combine(lower(q0),lower(q1),lower(q2),lower(q3));
        }
    }
    block.sums = _mm256_load_ps(sums);
}

// Per 256 weights Q4_K packs eight six-bit scales followed by eight
// six-bit minima, interleaving the high bits in the first eight bytes.
template<int blocks, bool narrow, class Multiply>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline float project(const Byte* p, const Block<narrow>* x, Multiply mul) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < blocks; ++i, p += 144, ++x) {
        uint32_t a,b,c;
        std::memcpy(&a,p+4,4);
        std::memcpy(&b,p+8,4);
        std::memcpy(&c,p+12,4);
        uint32_t s[2] = {a & 0x3f3f3f3fu, (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u)};
        __m128i minima = _mm_set_epi32(0,0, ((c>>4)&0x0f0f0f0f)|((b>>2)&0x30303030), b&0x3f3f3f3f);
        __m256i prod = _mm256_setzero_si256(), tail = prod;
        for (int j = 0; j < 4; ++j) {
            auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+16+j*32));
            auto lo = _mm256_and_si256(w,_mm256_set1_epi8(15));
            auto hi = _mm256_and_si256(_mm256_srli_epi16(w,4),_mm256_set1_epi8(15));
            // Pair sums are bounded by 2*15*128, so maddubs cannot saturate.
            auto pl = _mm256_maddubs_epi16(lo,x->groups[2*j]);
            auto ph = _mm256_maddubs_epi16(hi,x->groups[2*j+1]);
            auto sl = _mm256_set1_epi16((s[j/2] >> ((j%2)*16)) & 63);
            auto sh = _mm256_set1_epi16((s[j/2] >> ((j%2)*16+8)) & 63);
            prod = mul(prod,pl,sl);
            prod = mul(prod,ph,sh);
            if constexpr (!narrow) {
                tail = mul(tail,_mm256_maddubs_epi16(lo,x->low[2*j]),sl);
                tail = mul(tail,_mm256_maddubs_epi16(hi,x->low[2*j+1]),sh);
            }
        }
        if constexpr (!narrow) prod = _mm256_add_epi32(_mm256_slli_epi32(prod,7),tail);
        uint16_t d,m;
        std::memcpy(&d,p,2);
        std::memcpy(&m,p+2,2);
        auto offset = _mm256_mul_ps(x->sums, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(minima)));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod),_mm256_set1_ps(_cvtsh_ss(d)*x->scale),acc);
        acc = _mm256_fnmadd_ps(offset,_mm256_set1_ps(_cvtsh_ss(m)*x->scale),acc);
    }
    return reduce(acc);
}

template<int blocks, bool narrow>
float avx2(const Byte* p, const Block<narrow>* x) {
    return project<blocks>(p, x, [](__m256i sum, __m256i v, __m256i scale) {
        return _mm256_add_epi32(sum, _mm256_madd_epi16(v,scale));
    });
}

#if defined(__GNUC__) && __GNUC__ >= 12
#pragma GCC push_options
#pragma GCC target("avxvnni")
template<int blocks, bool narrow>
float vnni(const Byte* p, const Block<narrow>* x) {
    return project<blocks>(p, x, [](__m256i sum, __m256i v, __m256i scale) {
        return _mm256_dpwssd_avx_epi32(sum,v,scale);
    });
}
#pragma GCC pop_options
#endif

// A single thread per expert stalls the entire team on the slowest core.
// Each task writes a disjoint range and the final reduction keeps router order.
template<bool narrow, auto gate_up, auto down>
void run(const Byte* const* weights, const float* input, const int* ids,
         const float* probs, float* residual) {
    Block<narrow> x[8], packed[8][2];
    for (int i=0; i<8; ++i) pack(x[i], input+i*256);
    alignas(64) float outputs[8][2048], mid[8][512];
    #pragma omp parallel num_threads(8)
    {
        #pragma omp for schedule(dynamic,64)
        for (int k=0; k<8*512; ++k) {
            int e=k/512, j=k%512;
            size_t pos=(size_t(ids[e])*512+j)*8*144;
            float g=gate_up(weights[0]+pos,x);
            mid[e][j]=(g/(1.f+std::exp(-g))) * gate_up(weights[1]+pos,x);
        }
        #pragma omp for schedule(static)
        for (int k=0; k<16; ++k) pack(packed[k/2][k%2],mid[k/2]+(k%2)*256);
        #pragma omp for schedule(dynamic,64)
        for (int k=0; k<8*2048; ++k) {
            int e=k/2048, j=k%2048;
            size_t pos=(size_t(ids[e])*2048+j)*2*144;
            outputs[e][j]=down(weights[2]+pos,packed[e]);
        }
    }
    for (int k=0; k<8; ++k)
        for (int j=0; j<2048; ++j)
            residual[j] += probs[k]*outputs[k][j];
}
} // namespace

void Experts::host(const Byte* const* weights, const float* input, const int* ids,
                   const float* probs, float* residual) {
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni"))
        return run<use_int8,vnni<8,use_int8>,vnni<2,use_int8>>(weights,input,ids,probs,residual);
#endif
    run<use_int8,avx2<8,use_int8>,avx2<2,use_int8>>(weights,input,ids,probs,residual);
}
} // namespace fd3
