#include "expert_quant.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fd3::expert_quant;

template<int n, bool narrow, bool three>
void verify(const Byte* original, const Byte* packed, const float* input) {
    Block<narrow> x[n];
    double expected=0, bound=0;
    for (int b=0; b<n; ++b) {
        auto p=original+b*144;
        auto v=input+b*256;
        pack(x[b],v);
        float peak=0;
        for (int i=0;i<256;++i) peak=std::max(peak,std::abs(v[i]));
        float limit=narrow ? 127.f : 16383.f;
        for (int i=0;i<256;++i) {
            int j=i/32;
            int q=(p[16+j/2*32+i%32]>>(4*(j%2)))&15;
            int s=j<4 ? p[4+j]&63 : (p[8+j]&15)+((p[j]>>6)<<4);
            int m=j<4 ? p[8+j]&63 : (p[8+j]>>4)+((p[4+j]>>6)<<4);
            float d=1.f/128;
            if (three) {
                q=int(std::round(q*7./15));
                d=_cvtsh_ss(_cvtss_sh(d*(15.f/7),0));
            }
            float a=peak ? std::nearbyint(v[i]*(limit/peak))*(peak/limit) : 0;
            double term=(d*q*s-m/256.f)*a;
            expected+=term;
            bound+=std::abs(term);
        }
    }
    auto check=[&](float result) {
        if (!std::isfinite(result) || std::abs(result-expected)>1e-6*(1+bound))
            throw std::runtime_error("expert dot differs from scalar reference");
    };
    auto p=three ? packed : original;
    check(avx2<n,narrow,three>(p,x));
    if constexpr (!three) {
        Block<narrow> reversed[n];
        for (int i=0;i<n;++i) pack(reversed[i],input+(n-1-i)*256);
        std::array<const Block<narrow>*,2> pair{x,reversed};
        std::array expected{avx2<n,narrow>(p,x),avx2<n,narrow>(p,reversed)};
        if (avx2_rows<n,narrow>(p,pair)!=expected)
            throw std::runtime_error("paired expert changed activation order");
#if defined(__GNUC__) && __GNUC__ >= 12
        if (__builtin_cpu_supports("avxvnni") && vnni_rows<n,narrow>(p,pair)!=expected)
            throw std::runtime_error("paired VNNI expert differs from AVX2");
#endif
    }
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni")) check(vnni<n,narrow,three>(p,x));
#endif
}

template<int n>
void test(const Byte* a,const Byte* b,const float* x) {
    verify<n,false,false>(a,b,x);
    verify<n,true,false>(a,b,x);
    verify<n,false,true>(a,b,x);
    verify<n,true,true>(a,b,x);
}

int main() {
    std::mt19937 rng(17);
    std::vector<Byte> raw(blocks_per_matrix*144), packed(q3_bytes);
    for (auto& b:raw) b=Byte(rng());
    for (size_t i=0;i<raw.size();i+=144) {
        uint16_t scales[]={_cvtss_sh(1.f/128,0),_cvtss_sh(1.f/256,0)};
        std::memcpy(raw.data()+i,scales,4);
    }
    repack(packed.data(),raw.data());
    std::array<float,2048> x{};
    for (size_t i=0;i<blocks_per_matrix;i+=8) {
        auto a=raw.data()+i*144, b=packed.data()+i*112;
        test<8>(a,b,x.data());
        test<2>(a,b,x.data());
        for (auto& v:x) v=float(int(rng()%2001)-1000)/1000;
    }
}
