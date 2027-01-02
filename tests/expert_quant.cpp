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
        Block<narrow> shifted[n];
        std::array<float,n*256> permuted;
        std::rotate_copy(input,input+1,input+n*256,permuted.begin());
        for (int i=0;i<n;++i) pack(shifted[i],permuted.data()+i*256);
        std::array<const Block<narrow>*,3> group{x,reversed,shifted};
        std::array reference{expected[0],expected[1],avx2<n,narrow>(p,shifted)};
        if (avx2_rows<n,narrow>(p,group)!=reference)
            throw std::runtime_error("three-row expert differs from individual projections");
#if defined(__GNUC__) && __GNUC__ >= 12
        if (__builtin_cpu_supports("avxvnni") && vnni_rows<n,narrow>(p,pair)!=expected)
            throw std::runtime_error("paired VNNI expert differs from AVX2");
        if (__builtin_cpu_supports("avxvnni") && vnni_rows<n,narrow>(p,group)!=reference)
            throw std::runtime_error("three-row VNNI expert differs from AVX2");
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

// Decode the GGUF bytes independently and reproduce CUDA's 32 lane
// reduction, including signed -128 and partially aligned scale fields.
template<int n,bool narrow>
void verify_q8(const Byte* w,const float* x) {
    Block<narrow> first[n],second[n];
    float lane[32]{};
    for (int b=0;b<n;++b) {
        auto v=x+b*256;
        pack<true>(first[b],v);
        pack<true>(second[b],x+(n-1-b)*256);
        float peak=0;
        for (int i=0;i<256;++i) peak=std::max(peak,std::abs(v[i]));
        float limit=narrow ? 127.f : 16383.f;
        for (int j=0;j<64;++j) {
            auto p=w+(8*b+j/8)*34;
            uint16_t bits;
            std::memcpy(&bits,p,2);
            int dot=0;
            for (int k=0;k<4;++k) {
                int q=peak ? int(std::nearbyint(v[4*j+k]*(limit/peak))) : 0;
                dot+=int(int8_t(p[2+(j%8)*4+k]))*q;
            }
            lane[j%32]=std::fma(float(dot),_cvtsh_ss(bits)*(peak/limit),lane[j%32]);
        }
    }
    for (int s=16;s;s/=2)
        for (int i=0;i<s;++i) lane[i]+=lane[i+s];
    const Block<narrow> *a=first,*b=second;
    auto pair=q8_rows<n>(w,std::array{a,b});
    if (pair[0]!=lane[0] || pair[0]!=q8_rows<n>(w,std::array{a})[0] ||
        pair[1]!=q8_rows<n>(w,std::array{b})[0])
        throw std::runtime_error("Q8_0 expert differs from scalar or single-row result");
}

void test_merge() {
    std::mt19937 rng(901);
    std::vector<float> values(8*2048+8), residual(2048+2);
    for (auto& v:values) v=float(int(rng()%2001)-1000)/113;
    for (auto& v:residual) v=float(int(rng()%2001)-1000)/79;
    const float weights[]={.318f,.251f,.173f,.122f,.081f,.033f,.018f,.004f};
    auto row=[&](int k){ return values.data()+k*2049; };
    auto expected=residual;
    for (int k=0;k<8;++k)
        for (int i=0;i<2048;++i)
            expected[i+1]=std::fma(weights[k],row(k)[i],expected[i+1]);
    accumulate_ranks(row,weights,residual.data()+1);
    if (std::memcmp(expected.data(),residual.data(),expected.size()*sizeof(float)))
        throw std::runtime_error("expert merge changed the ordered FMA result");
}

int main() {
    test_merge();
    std::mt19937 rng(17);
    std::vector<Byte> raw(blocks_per_matrix*144), packed(q3_bytes);
    for (auto& b:raw) b=Byte(rng());
    for (size_t i=0;i<raw.size();i+=144) {
        uint16_t scales[]={_cvtss_sh(1.f/128,0),_cvtss_sh(1.f/256,0)};
        std::memcpy(raw.data()+i,scales,4);
    }
    repack(packed.data(),raw.data());
    std::array<float,2048> x{};
    std::array<Byte,8*272> q8{};
    for (size_t i=0;i<blocks_per_matrix;i+=8) {
        auto a=raw.data()+i*144, b=packed.data()+i*112;
        test<8>(a,b,x.data());
        test<2>(a,b,x.data());
        for (auto& v:q8) v=Byte(rng());
        for (size_t j=0;j<q8.size();j+=34) {
            auto scale=_cvtss_sh(float(rng()%127)/4096,0);
            std::memcpy(q8.data()+j,&scale,2);
        }
        verify_q8<8,false>(q8.data(),x.data());
        verify_q8<2,false>(q8.data(),x.data());
        verify_q8<8,true>(q8.data(),x.data());
        verify_q8<2,true>(q8.data(),x.data());
        for (auto& v:x) v=float(int(rng()%2001)-1000)/1000;
    }
}
