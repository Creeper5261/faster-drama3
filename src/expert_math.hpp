#pragma once
#include <cmath>

// Cubic coefficients from Arm optimized-routines v23.01, math/exp2f_data.c.
// Copyright (c) 2017-2018, Arm Limited. Used under the MIT license.
/*
Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

namespace fd3::gate_detail {
// Rounded binary64 powers 2^(i/32), for 0 <= i < 32.
#ifdef __CUDA_ARCH__
static __device__ __constant__ double powers[32] = {
#else
inline constexpr double powers[32] = {
#endif
    0x1.0000000000000p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
    0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
    0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
    0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
    0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
    0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f090p+0, 0x1.a5503b23e255dp+0,
    0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
    0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e4540p+0,
};
}

namespace fd3 {
// Match the original x86 cold path's expf rounding, including the
// approximation at FP32 rounding boundaries. A single ULP here can
// change a block scale and eventually the autoregressive trajectory.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float rounded_exp(float x) {
    if (!(x >= -104.f && x <= 89.f)) return ::expf(x);
    double t = double(x) * 0x1.71547652b82fep+5;
    int k = int(::nearbyint(t));
    double r = t - k;
    double hi = ::fma(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    double lo = ::fma(0x1.62e42ff0c52d6p-6, r, 1.);
    double base = ::ldexp(gate_detail::powers[k & 31], k >> 5);
    return static_cast<float>(base * ::fma(hi, r*r, lo));
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float expert_activation(float gate, float up) {
    if (gate > 18.f) return gate * up;
    if (gate < -89.f) return -0.f * up;
    return (gate / (1.f + rounded_exp(-gate))) * up;
}
} // namespace fd3
