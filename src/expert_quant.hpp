#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace fd3::expert_quant {
using Byte = unsigned char;

// Keep four independent vectors live across all eight ranks. The probabilities
// and expert rows can start at arbitrary offsets in the host staging buffer.
template<class Lookup>
inline void accumulate_ranks(Lookup row, const float* probs, float* residual) {
    const float* values[8];
    __m256 weights[8];
    for (int k=0;k<8;++k) {
        values[k]=row(k);
        weights[k]=_mm256_set1_ps(probs[k]);
    }
    for (int i=0;i<2048;i+=32) {
        __m256 v[4];
        for (int t=0;t<4;++t) v[t]=_mm256_loadu_ps(residual+i+t*8);
#if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 8
#endif
        for (int k=0;k<8;++k)
            for (int t=0;t<4;++t)
                v[t]=_mm256_fmadd_ps(weights[k],_mm256_loadu_ps(values[k]+i+t*8),v[t]);
        for (int t=0;t<4;++t) _mm256_storeu_ps(residual+i+t*8,v[t]);
    }
}

template<bool narrow>
struct alignas(32) Block {
    __m256i groups[8];
    __m256i low[narrow ? 1 : 8];
    __m256 sums;
    float scale;
};

inline float reduce(__m256 a) {
    auto v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v,v,1)));
}

// INT8 uses one signed byte per value. The reference path uses
// signed 15-bit activations. Splitting q as 128*upper + lower permits two
// exact AVX2 byte dot products without the error of an 8-bit activation.
template<bool q8=false, bool narrow>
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
        if constexpr (q8 && !narrow) {
            // Two signed 16-bit vectors in the same order as unpacklo/hi
            // of the 32 signed weights. Pack once per input, not per row.
            block.groups[j] = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0,q2),0xd8);
            block.low[j] = _mm256_permute4x64_epi64(_mm256_packs_epi32(q1,q3),0xd8);
        } else if constexpr (narrow) {
            block.groups[j] = combine(q0,q1,q2,q3);
        } else {
            auto upper = [](__m256i v) { return _mm256_srai_epi32(v,7); };
            auto lower = [](__m256i v) { return _mm256_and_si256(v,_mm256_set1_epi32(127)); };
            block.groups[j] = combine(upper(q0),upper(q1),upper(q2),upper(q3));
            block.low[j] = combine(lower(q0),lower(q1),lower(q2),lower(q3));
        }
    }
    if constexpr (!q8) block.sums = _mm256_load_ps(sums);
}

// A Q8_0 block stores one half scale and 32 signed bytes. Each lane
// accumulates four adjacent products as in CUDA dp4a. Keep the same
// 32 independent FMA chains and 16,8,4,2,1 reduction in both backends.
template<int blocks, bool narrow, size_t rows>
inline std::array<float,rows> q8_rows(const Byte* p,
                                      const std::array<const Block<narrow>*,rows>& inputs) {
    __m256 acc[rows][4]{};
    for (int i=0;i<blocks;++i) {
        for (int g=0;g<8;++g,p+=34) {
            uint16_t bits;
            std::memcpy(&bits,p,2);
            float d=_cvtsh_ss(bits);
            auto w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+2));
            auto sign=_mm256_cmpgt_epi8(_mm256_setzero_si256(),w);
            auto lo=_mm256_unpacklo_epi8(w,sign), hi=_mm256_unpackhi_epi8(w,sign);
            for (size_t r=0;r<rows;++r) {
                const auto& x=inputs[r][i];
                __m256i a,b;
                if constexpr (narrow) {
                    auto v=x.groups[g];
                    auto s=_mm256_cmpgt_epi8(_mm256_setzero_si256(),v);
                    a=_mm256_unpacklo_epi8(v,s);
                    b=_mm256_unpackhi_epi8(v,s);
                } else {
                    a=x.groups[g];
                    b=x.low[g];
                }
                auto dot=_mm256_hadd_epi32(_mm256_madd_epi16(lo,a),_mm256_madd_epi16(hi,b));
                auto& sum=acc[r][g%4];
                sum=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(d*x.scale),sum);
            }
        }
    }
    std::array<float,rows> out;
    for (size_t r=0;r<rows;++r) {
        auto a=acc[r];
        out[r]=reduce(_mm256_add_ps(_mm256_add_ps(a[0],a[2]),_mm256_add_ps(a[1],a[3])));
    }
    return out;
}

// Per 256 weights Q4_K packs eight six-bit scales followed by eight
// six-bit minima, interleaving the high bits in the first eight bytes.
// Share nibble and scale unpacking across prompt rows. Keep one
// accumulator per input, in exactly the same order as single-row decode.
template<int blocks, bool narrow, bool three, size_t rows, class Multiply>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline std::array<float,rows> project(const Byte* p,
                                      const std::array<const Block<narrow>*,rows>& inputs, Multiply mul) {
    __m256 acc[rows]{};
    for (int i = 0; i < blocks; ++i, p += three ? 112 : 144) {
        uint32_t a,b,c;
        std::memcpy(&a,p+4,4);
        std::memcpy(&b,p+8,4);
        std::memcpy(&c,p+12,4);
        uint32_t s[2] = {a & 0x3f3f3f3fu, (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u)};
        __m128i minima = _mm_set_epi32(0,0, ((c>>4)&0x0f0f0f0f)|((b>>2)&0x30303030), b&0x3f3f3f3f);
        __m256i prod[rows]{}, tail[rows]{};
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
            auto sl = _mm256_set1_epi16((s[j/2] >> ((j%2)*16)) & 63);
            auto sh = _mm256_set1_epi16((s[j/2] >> ((j%2)*16+8)) & 63);
            for(size_t r=0;r<rows;++r) {
                const auto& x=inputs[r][i];
                auto pl = _mm256_maddubs_epi16(lo,x.groups[2*j]);
                auto ph = _mm256_maddubs_epi16(hi,x.groups[2*j+1]);
                prod[r] = mul(prod[r],pl,sl);
                prod[r] = mul(prod[r],ph,sh);
                if constexpr (!narrow) {
                    tail[r] = mul(tail[r],_mm256_maddubs_epi16(lo,x.low[2*j]),sl);
                    tail[r] = mul(tail[r],_mm256_maddubs_epi16(hi,x.low[2*j+1]),sh);
                }
            }
        }
        uint16_t d,m;
        std::memcpy(&d,p,2);
        std::memcpy(&m,p+2,2);
        for(size_t r=0;r<rows;++r) {
            const auto& x=inputs[r][i];
            if constexpr (!narrow) prod[r] = _mm256_add_epi32(_mm256_slli_epi32(prod[r],7),tail[r]);
            auto offset = _mm256_mul_ps(x.sums, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(minima)));
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod[r]),_mm256_set1_ps(_cvtsh_ss(d)*x.scale),acc[r]);
            acc[r] = _mm256_fnmadd_ps(offset,_mm256_set1_ps(_cvtsh_ss(m)*x.scale),acc[r]);
        }
    }
    std::array<float,rows> result;
    for(size_t r=0;r<rows;++r) result[r]=reduce(acc[r]);
    return result;
}

template<int blocks, bool narrow, bool three=false, size_t rows>
std::array<float,rows> avx2_rows(const Byte* p, const std::array<const Block<narrow>*,rows>& x) {
    return project<blocks,narrow,three>(p, x, [](__m256i sum, __m256i v, __m256i scale) {
        return _mm256_add_epi32(sum, _mm256_madd_epi16(v,scale));
    });
}

template<int blocks, bool narrow, bool three=false>
float avx2(const Byte* p, const Block<narrow>* x) {
    return avx2_rows<blocks,narrow,three>(p,std::array{x})[0];
}

#if defined(__GNUC__) && __GNUC__ >= 12
#pragma GCC push_options
#pragma GCC target("avxvnni")
template<int blocks, bool narrow, bool three=false, size_t rows>
std::array<float,rows> vnni_rows(const Byte* p, const std::array<const Block<narrow>*,rows>& x) {
    return project<blocks,narrow,three>(p, x, [](__m256i sum, __m256i v, __m256i scale) {
        return _mm256_dpwssd_avx_epi32(sum,v,scale);
    });
}

template<int blocks, bool narrow, bool three=false>
float vnni(const Byte* p, const Block<narrow>* x) {
    return vnni_rows<blocks,narrow,three>(p,std::array{x})[0];
}
#pragma GCC pop_options
#endif

// A projection is 512 x 2048 (or transposed). The experimental
// layout keeps the Q4_K metadata and uses two low planes plus one
// shared high plane. It is private to CPU execution, not GGUF Q3_K.
constexpr size_t blocks_per_matrix = 4096;
constexpr size_t q3_bytes = blocks_per_matrix * 112;

inline void repack(Byte* dst, const Byte* src) {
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
} // namespace fd3::expert_quant
