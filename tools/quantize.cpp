// Adapted from llama.cpp fd36a77, ggml/src/ggml-quants.c, specifically
// make_qkx2_quants, quantize_row_q4_K_ref and quantize_row_q8_0_ref.
// Copyright (c) 2023-2026 The ggml authors. MIT, see ggml-LICENSE.
#include "quantize.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

namespace fd3::convert {
namespace {
using Byte = unsigned char;

float store_half(Byte* dst, float value) {
    std::uint16_t bits = _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT);
    std::memcpy(dst, &bits, sizeof bits);
    return _cvtsh_ss(bits);
}

int nearest(float value) {
    return _mm_cvtss_si32(_mm_set_ss(value));
}

// The eight 32-value groups have independent fits. Process one per AVX lane
// to preserve the order of each reduction and the dependency between trials.
// Only fuse the explicit multiply-adds below. Contracting the RMS and
// weighted sums can change the selected levels on borderline inputs.
// The best intercept at step n determines the search interval at step n+1.
using V = __m256;
inline V scalar(float v) { return _mm256_set1_ps(v); }
inline V select(V mask, V yes, V no) { return _mm256_blendv_ps(no, yes, mask); }
inline V positive(V v) { return _mm256_cmp_ps(v, scalar(0), _CMP_GT_OQ); }
inline V level(V v) {
    return _mm256_round_ps(_mm256_max_ps(scalar(0), _mm256_min_ps(scalar(15), v)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

static void fit(const float* src, float* slope, float* bias, Byte* levels) {
    V x[32], weights[32], best_levels[32], trial[32];
    V sum2 = scalar(0);
    auto idx = _mm256_setr_epi32(0,32,64,96,128,160,192,224);
    for (int i = 0; i < 32; ++i) {
        x[i] = _mm256_i32gather_ps(src+i, idx, 4);
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(x[i], x[i]));
    }
    V rms = _mm256_sqrt_ps(_mm256_mul_ps(sum2, scalar(1.f/32)));
    V sw = scalar(0), sx = scalar(0), lo = x[0], hi = x[0];
    for (int i = 0; i < 32; ++i) {
        lo = _mm256_min_ps(lo,x[i]);
        hi = _mm256_max_ps(hi,x[i]);
        weights[i] = _mm256_add_ps(rms, _mm256_andnot_ps(scalar(-0.f), x[i]));
        sw = _mm256_add_ps(sw, weights[i]);
        sx = _mm256_add_ps(sx, _mm256_mul_ps(weights[i], x[i]));
    }
    lo = _mm256_min_ps(lo, scalar(0));
    V active = positive(_mm256_sub_ps(hi,lo));
    V range = select(active, _mm256_sub_ps(hi,lo), scalar(1));
    V inv = _mm256_div_ps(scalar(15), range);
    V scale = select(active, _mm256_div_ps(scalar(1),inv), scalar(0));
    V best = scalar(0);
    for (int i = 0; i < 32; ++i) {
        best_levels[i] = level(_mm256_mul_ps(inv, _mm256_sub_ps(x[i],lo)));
        V diff = _mm256_sub_ps(_mm256_fmadd_ps(scale,best_levels[i],lo), x[i]);
        best = _mm256_add_ps(best, _mm256_mul_ps(weights[i], _mm256_mul_ps(diff,diff)));
    }
    for (int step = 0; step <= 20; ++step) {
        range = select(active, _mm256_sub_ps(hi, lo), scalar(1));
        inv = _mm256_div_ps(scalar(-1.f+0.1f*step+15.f),range);
        V sl = scalar(0), sl2 = scalar(0), sxl = scalar(0);
        for (int i = 0; i < 32; ++i) {
            V l = trial[i] = level(_mm256_mul_ps(inv,_mm256_sub_ps(x[i],lo)));
            V wl = _mm256_mul_ps(weights[i],l);
            sl = _mm256_add_ps(sl,wl);
            sl2 = _mm256_fmadd_ps(wl,l,sl2);
            sxl = _mm256_fmadd_ps(wl,x[i],sxl);
        }
        V det = _mm256_fmsub_ps(sw, sl2, _mm256_mul_ps(sl,sl));
        V valid = _mm256_and_ps(active, positive(det));
        det = select(valid, det, scalar(1));
        V a = _mm256_div_ps(_mm256_fmsub_ps(sw, sxl, _mm256_mul_ps(sx,sl)), det);
        V b = _mm256_div_ps(_mm256_fmsub_ps(sl2, sx, _mm256_mul_ps(sl,sxl)), det);
        a = select(positive(b),_mm256_div_ps(sxl, select(positive(sl2),sl2,scalar(1))),a);
        b = select(positive(b),scalar(0),b);
        V error = scalar(0);
        for (int i = 0; i < 32; ++i) {
            V diff = _mm256_sub_ps(_mm256_fmadd_ps(a,trial[i],b),x[i]);
            error = _mm256_add_ps(error, _mm256_mul_ps(weights[i], _mm256_mul_ps(diff,diff)));
        }
        V improve = _mm256_and_ps(valid,_mm256_cmp_ps(error,best,_CMP_LT_OQ));
        if (!_mm256_movemask_ps(improve)) continue;
        best = select(improve,error,best);
        lo = select(improve,b,lo);
        scale = select(improve,a,scale);
        for (int i = 0; i < 32; ++i)
            best_levels[i] = select(improve,trial[i],best_levels[i]);
    }
    _mm256_storeu_ps(slope,scale);
    _mm256_storeu_ps(bias,_mm256_xor_ps(lo,scalar(-0.f)));
    alignas(32) int lanes[8];
    for (int i = 0; i < 32; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), _mm256_cvttps_epi32(best_levels[i]));
        for (int g = 0; g < 8; ++g) levels[g*32+i] = lanes[g];
    }
}
}

void quantize_q4_k(const float* src, Byte* dst, std::size_t count) {
    if (count % 256) throw std::invalid_argument("Q4_K requires whole blocks");
    for (; count; count -= 256, src += 256, dst += 144) {
        Byte levels[256];
        float scale[8], bias[8], max_s = 0, max_b = 0;
        fit(src,scale,bias,levels);
        for (int g = 0; g < 8; ++g) {
            max_s = std::max(max_s, scale[g]);
            max_b = std::max(max_b, bias[g]);
        }
        const float inv_s = max_s > 0 ? 63.f/max_s : 0;
        const float inv_b = max_b > 0 ? 63.f/max_b : 0;
        const float d = store_half(dst, max_s/63.f);
        const float dm = store_half(dst+2, max_b/63.f);
        Byte* meta = dst+4;
        for (int g = 0; g < 8; ++g) {
            int s = std::clamp(nearest(inv_s*scale[g]), 0, 63);
            int b = std::clamp(nearest(inv_b*bias[g]), 0, 63);
            if (g < 4) {
                meta[g] = s;
                meta[g+4] = b;
            } else {
                meta[g+4] = (s & 15) | ((b & 15) << 4);
                meta[g-4] |= (s >> 4) << 6;
                meta[g] |= (b >> 4) << 6;
            }
            if (d*s == 0) continue;
            for (int i = 32*g; i < 32*g+32; ++i)
                levels[i] = std::clamp(nearest((src[i]+dm*b)/(d*s)), 0, 15);
        }
        for (int i = 0; i < 256; i += 64)
            for (int j = 0; j < 32; ++j)
                dst[16+i/2+j] = levels[i+j] | (levels[i+j+32] << 4);
    }
}

void quantize_q8_0(const float* src, Byte* dst, std::size_t count) {
    if (count % 32) throw std::invalid_argument("Q8_0 requires whole blocks");
    for (; count; count -= 32, src += 32, dst += 34) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(src[i]));
        float d = amax/127.f;
        float inv = d ? 1.f/d : 0;
        store_half(dst, d);
        for (int i = 0; i < 32; ++i)
            dst[i+2] = static_cast<Byte>(static_cast<int>(std::round(src[i]*inv)));
    }
}
}
