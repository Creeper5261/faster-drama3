#pragma once
#include <cmath>

namespace fd3 {
// Match the same rounded FP32 exponential on both processors. Small libm
// differences can otherwise move the next 256-element block across a tie.
// Reduce to [-ln(2)/2, ln(2)/2] and evaluate exp through degree 11 in
// double (Taylor remainder < 1e-14). Only one evaluation per gate row.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float expert_activation(float gate, float up) {
    if (gate > 18.f) return gate * up;
    if (gate < -89.f) return -0.f * up;
    double x = -double(gate);
    double k = ::nearbyint(x * 1.4426950408889634);
    double r = ::fma(-k, 0.6931471805599453, x);
    double p = 1. / 39916800.;
    p = ::fma(r,p,1. / 3628800.);
    p = ::fma(r,p,1. / 362880.);
    p = ::fma(r,p,1. / 40320.);
    p = ::fma(r,p,1. / 5040.);
    p = ::fma(r,p,1. / 720.);
    p = ::fma(r,p,1. / 120.);
    p = ::fma(r,p,1. / 24.);
    p = ::fma(r,p,1. / 6.);
    p = ::fma(r,p,0.5);
    p = ::fma(r,p,1.);
    p = ::fma(r,p,1.);
    float e = static_cast<float>(::ldexp(p,int(k)));
    return (gate / (1.f + e)) * up;
}
} // namespace fd3
