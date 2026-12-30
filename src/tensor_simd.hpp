#pragma once
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

// Keep eight independent accumulators and the same reduction tree on both CPUs.
namespace fd3::simd {
using Byte = unsigned char;
#if defined(__aarch64__)
struct Lanes {
    float32x4_t lo, hi;
};
inline float half(const Byte* p) {
    __fp16 h;
    std::memcpy(&h, p, sizeof(h));
    return h;
}
inline Lanes load(const float* p) { return {vld1q_f32(p), vld1q_f32(p+4)}; }
inline Lanes splat(float v) { return {vdupq_n_f32(v), vdupq_n_f32(v)}; }
inline void store(float* p, Lanes v) {
    vst1q_f32(p, v.lo);
    vst1q_f32(p+4, v.hi);
}
inline Lanes fp16(const Byte* p) {
    auto h = vreinterpretq_f16_u8(vld1q_u8(p));
    return {vcvt_f32_f16(vget_low_f16(h)), vcvt_f32_f16(vget_high_f16(h))};
}
inline Lanes widen(int8x8_t v) {
    auto s = vmovl_s8(v);
    return {vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(s)))};
}
inline Lanes q8(const Byte* p) { return widen(vreinterpret_s8_u8(vld1_u8(p))); }
inline Lanes q4(const Byte* p, bool high, Lanes scale, Lanes bias) {
    auto u = vld1_u8(p);
    u = high ? vshr_n_u8(u, 4) : vand_u8(u, vdup_n_u8(15));
    auto w = widen(vreinterpret_s8_u8(u));
    return {vfmaq_f32(vnegq_f32(bias.lo), w.lo, scale.lo),
            vfmaq_f32(vnegq_f32(bias.hi), w.hi, scale.hi)};
}
inline Lanes mul(Lanes a, Lanes b) {
    return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)};
}
inline Lanes madd(Lanes a, Lanes b, Lanes c) {
    return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}
inline float sum(Lanes a) {
    auto b = vaddq_f32(a.lo, a.hi);
    auto c = vadd_f32(vget_low_f32(b), vget_high_f32(b));
    return vget_lane_f32(c, 0) + vget_lane_f32(c, 1);
}
#else
using Lanes = __m256;
inline float half(const Byte* p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return _cvtsh_ss(bits);
}
inline float sum(__m256 a) {
    auto b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    b = _mm_add_ps(b, _mm_movehl_ps(b,b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b,b,1)));
}
inline Lanes q8(const Byte* p) {
    auto a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a));
}
inline Lanes load(const float* p) { return _mm256_loadu_ps(p); }
inline Lanes splat(float v) { return _mm256_set1_ps(v); }
inline void store(float* p, Lanes v) { _mm256_storeu_ps(p, v); }
inline Lanes fp16(const Byte* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
inline Lanes q4(const Byte* p, bool high, Lanes scale, Lanes bias) {
    auto u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    if (high) u = _mm_srli_epi16(u, 4);
    u = _mm_and_si128(u, _mm_set1_epi8(15));
    return _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u)), scale, bias);
}
inline Lanes mul(Lanes a, Lanes b) { return _mm256_mul_ps(a, b); }
inline Lanes madd(Lanes a, Lanes b, Lanes c) { return _mm256_fmadd_ps(a, b, c); }
#endif
} // namespace fd3::simd
