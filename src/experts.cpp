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
template<int blocks, bool narrow, bool three, class Multiply>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline float project(const Byte* p, const Block<narrow>* x, Multiply mul) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < blocks; ++i, p += three ? 112 : 144, ++x) {
        uint32_t a,b,c;
        std::memcpy(&a,p+4,4);
        std::memcpy(&b,p+8,4);
        std::memcpy(&c,p+12,4);
        uint32_t s[2] = {a & 0x3f3f3f3fu, (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u)};
        __m128i minima = _mm_set_epi32(0,0, ((c>>4)&0x0f0f0f0f)|((b>>2)&0x30303030), b&0x3f3f3f3f);
        __m256i prod = _mm256_setzero_si256(), tail = prod;
        for (int j = 0; j < 4; ++j) {
            __m256i lo,hi;
            if constexpr (three) {
                auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+16+j/2*32));
                auto h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+80));
                auto pair = [&](int index) {
                    auto low = _mm256_and_si256(_mm256_srli_epi16(w,(index%4)*2),_mm256_set1_epi8(3));
                    auto high = _mm256_and_si256(_mm256_srli_epi16(h,index),_mm256_set1_epi8(1));
                    return _mm256_or_si256(low,_mm256_slli_epi16(high,2));
                };
                lo=pair(j*2);
                hi=pair(j*2+1);
            } else {
                auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+16+j*32));
                lo = _mm256_and_si256(w,_mm256_set1_epi8(15));
                hi = _mm256_and_si256(_mm256_srli_epi16(w,4),_mm256_set1_epi8(15));
            }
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

template<int blocks, bool narrow, bool three=false>
float avx2(const Byte* p, const Block<narrow>* x) {
    return project<blocks,narrow,three>(p, x, [](__m256i sum, __m256i v, __m256i scale) {
        return _mm256_add_epi32(sum, _mm256_madd_epi16(v,scale));
    });
}

#if defined(__GNUC__) && __GNUC__ >= 12
#pragma GCC push_options
#pragma GCC target("avxvnni")
template<int blocks, bool narrow, bool three=false>
float vnni(const Byte* p, const Block<narrow>* x) {
    return project<blocks,narrow,three>(p, x, [](__m256i sum, __m256i v, __m256i scale) {
        return _mm256_dpwssd_avx_epi32(sum,v,scale);
    });
}
#pragma GCC pop_options
#endif

// A projection is 512 x 2048 (or transposed). The experimental
// layout keeps the Q4_K metadata and uses two low planes plus one
// shared high plane. It is private to CPU execution, not GGUF Q3_K.
constexpr size_t blocks_per_matrix = 4096;
constexpr size_t q3_bytes = blocks_per_matrix * 112;
constexpr int fraction = FD3_HOST_Q3_PERCENT;
static_assert(fraction == 0 || fraction == 50 || fraction == 100);

void repack(Byte* dst, const Byte* src) {
    for (size_t b=0; b<blocks_per_matrix; ++b, src+=144, dst+=112) {
        std::memcpy(dst,src,16);
        uint16_t scale;
        std::memcpy(&scale,src,2);
        scale = _cvtss_sh(_cvtsh_ss(scale)*(15.f/7),0);
        std::memcpy(dst,&scale,2);
        std::memset(dst+16,0,96);
        for (int g=0; g<8; ++g) {
            for (int i=0; i<32; ++i) {
                unsigned v=(src[16+g/2*32+i] >> (4*(g%2))) & 15;
                unsigned code=(v*7+7)/15;
                dst[16+g/4*32+i] |= (code&3) << (2*(g%4));
                dst[80+i] |= (code>>2) << g;
            }
        }
    }
}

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
