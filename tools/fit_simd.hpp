#pragma once
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

// One independent Q4_K fit per lane. Each lane reads one 32-value group.
namespace fd3::convert::simd {
#if defined(__aarch64__)
using V = float32x4_t;
using Mask = uint32x4_t;
constexpr int width = 4;

inline float store_half(unsigned char* dst, float value) {
    __fp16 h = static_cast<__fp16>(value);
    std::memcpy(dst, &h, sizeof h);
    return h;
}
inline int nearest(float value) { return vcvtns_s32_f32(value); }
inline V gather(const float* p) { return V{p[0], p[32], p[64], p[96]}; }
inline void store(float* dst, V v) { vst1q_f32(dst, v); }
inline void levels(int* dst, V v) { vst1q_s32(dst, vcvtq_s32_f32(v)); }
inline V scalar(float v) { return vdupq_n_f32(v); }
inline V select(Mask m, V yes, V no) { return vbslq_f32(m, yes, no); }
inline Mask less(V a, V b) { return vcltq_f32(a, b); }
inline Mask both(Mask a, Mask b) { return vandq_u32(a, b); }
inline bool any(Mask m) { return vmaxvq_u32(m) != 0; }
inline V add(V a, V b) { return vaddq_f32(a, b); }
inline V sub(V a, V b) { return vsubq_f32(a, b); }
inline V mul(V a, V b) { return vmulq_f32(a, b); }
inline V divide(V a, V b) { return vdivq_f32(a, b); }
inline V madd(V a, V b, V c) { return vfmaq_f32(c, a, b); }
inline V neg(V v) { return vnegq_f32(v); }
inline V magnitude(V v) { return vabsq_f32(v); }
inline V root(V v) { return vsqrtq_f32(v); }
inline V lower(V a, V b) { return vminq_f32(a, b); }
inline V upper(V a, V b) { return vmaxq_f32(a, b); }
inline V round_even(V v) { return vrndnq_f32(v); }
#else
using V = __m256;
using Mask = __m256;
constexpr int width = 8;

inline float store_half(unsigned char* dst, float value) {
    std::uint16_t bits = _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT);
    std::memcpy(dst, &bits, sizeof bits);
    return _cvtsh_ss(bits);
}
inline int nearest(float value) { return _mm_cvtss_si32(_mm_set_ss(value)); }
inline V gather(const float* p) {
    return _mm256_i32gather_ps(p, _mm256_setr_epi32(0,32,64,96,128,160,192,224), 4);
}
inline void store(float* dst, V v) { _mm256_storeu_ps(dst, v); }
inline void levels(int* dst, V v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_cvttps_epi32(v));
}
inline V scalar(float v) { return _mm256_set1_ps(v); }
inline V select(Mask m, V yes, V no) { return _mm256_blendv_ps(no, yes, m); }
inline Mask less(V a, V b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
inline Mask both(Mask a, Mask b) { return _mm256_and_ps(a, b); }
inline bool any(Mask m) { return _mm256_movemask_ps(m) != 0; }
inline V add(V a, V b) { return _mm256_add_ps(a, b); }
inline V sub(V a, V b) { return _mm256_sub_ps(a, b); }
inline V mul(V a, V b) { return _mm256_mul_ps(a, b); }
inline V divide(V a, V b) { return _mm256_div_ps(a, b); }
inline V madd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
inline V neg(V v) { return _mm256_xor_ps(v, scalar(-0.f)); }
inline V magnitude(V v) { return _mm256_andnot_ps(scalar(-0.f), v); }
inline V root(V v) { return _mm256_sqrt_ps(v); }
inline V lower(V a, V b) { return _mm256_min_ps(a, b); }
inline V upper(V a, V b) { return _mm256_max_ps(a, b); }
inline V round_even(V v) {
    return _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#endif
inline Mask positive(V v) { return less(scalar(0), v); }
inline V msub(V a, V b, V c) { return madd(a, b, neg(c)); }
inline V level(V v) { return round_even(upper(scalar(0), lower(scalar(15), v))); }
} // namespace fd3::convert::simd
