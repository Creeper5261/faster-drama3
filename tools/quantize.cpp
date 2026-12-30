// Adapted from llama.cpp fd36a77, ggml/src/ggml-quants.c, specifically
// make_qkx2_quants, quantize_row_q4_K_ref and quantize_row_q8_0_ref.
// Copyright (c) 2023-2026 The ggml authors. MIT, see ggml-LICENSE.
#include "quantize.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "fit_simd.hpp"
#include <stdexcept>

namespace fd3::convert {
namespace {
using Byte = unsigned char;

using namespace simd;

// Only fuse the explicit multiply-adds below. Contracting the RMS and
// weighted sums can change the selected levels on borderline inputs.
// The best intercept at step n determines the search interval at step n+1.
static void fit(const float* src, float* slope, float* bias, Byte* levels) {
    V x[32], weights[32], best_levels[32], trial[32];
    V sum2 = scalar(0);
    for (int i = 0; i < 32; ++i) {
        x[i] = gather(src+i);
        sum2 = add(sum2, mul(x[i], x[i]));
    }
    V rms = root(mul(sum2, scalar(1.f/32)));
    V sw = scalar(0), sx = scalar(0), lo = x[0], hi = x[0];
    for (int i = 0; i < 32; ++i) {
        lo = lower(lo,x[i]);
        hi = upper(hi,x[i]);
        weights[i] = add(rms, magnitude(x[i]));
        sw = add(sw, weights[i]);
        sx = add(sx, mul(weights[i], x[i]));
    }
    lo = lower(lo, scalar(0));
    Mask active = positive(sub(hi,lo));
    V range = select(active, sub(hi,lo), scalar(1));
    V inv = divide(scalar(15), range);
    V scale = select(active, divide(scalar(1),inv), scalar(0));
    V best = scalar(0);
    for (int i = 0; i < 32; ++i) {
        best_levels[i] = level(mul(inv, sub(x[i],lo)));
        V diff = sub(madd(scale,best_levels[i],lo), x[i]);
        best = add(best, mul(weights[i], mul(diff,diff)));
    }
    for (int step = 0; step <= 20; ++step) {
        range = select(active, sub(hi, lo), scalar(1));
        inv = divide(scalar(-1.f+0.1f*step+15.f),range);
        V sl = scalar(0), sl2 = scalar(0), sxl = scalar(0);
        for (int i = 0; i < 32; ++i) {
            V l = trial[i] = level(mul(inv,sub(x[i],lo)));
            V wl = mul(weights[i],l);
            sl = add(sl,wl);
            sl2 = madd(wl,l,sl2);
            sxl = madd(wl,x[i],sxl);
        }
        V det = msub(sw, sl2, mul(sl,sl));
        Mask valid = both(active, positive(det));
        det = select(valid, det, scalar(1));
        V a = divide(msub(sw, sxl, mul(sx,sl)), det);
        V b = divide(msub(sl2, sx, mul(sl,sxl)), det);
        a = select(positive(b),divide(sxl, select(positive(sl2),sl2,scalar(1))),a);
        b = select(positive(b),scalar(0),b);
        V error = scalar(0);
        for (int i = 0; i < 32; ++i) {
            V diff = sub(madd(a,trial[i],b),x[i]);
            error = add(error, mul(weights[i], mul(diff,diff)));
        }
        Mask improve = both(valid,less(error,best));
        if (!any(improve)) continue;
        best = select(improve,error,best);
        lo = select(improve,b,lo);
        scale = select(improve,a,scale);
        for (int i = 0; i < 32; ++i)
            best_levels[i] = select(improve,trial[i],best_levels[i]);
    }
    store(slope,scale);
    store(bias,neg(lo));
    int lanes[width];
    for (int i = 0; i < 32; ++i) {
        simd::levels(lanes, best_levels[i]);
        for (int g = 0; g < width; ++g) levels[g*32+i] = lanes[g];
    }
}
}

void quantize_q4_k(const float* src, Byte* dst, std::size_t count) {
    if (count % 256) throw std::invalid_argument("Q4_K requires whole blocks");
    for (; count; count -= 256, src += 256, dst += 144) {
        Byte levels[256];
        float scale[8], bias[8], max_s = 0, max_b = 0;
        for (int group = 0; group < 8; group += simd::width)
            fit(src+32*group, scale+group, bias+group, levels+32*group);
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
