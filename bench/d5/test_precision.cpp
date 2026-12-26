#include "precision.hpp"
#include <algorithm>
#include <random>
#include <stdexcept>

using namespace fd3::lab;

int main() {
    std::mt19937 rng(17);
    alignas(32) float input[2048], packed[2048];
    Byte bytes[8*144];
    bool changed=false;
    for (int trial=0;trial<40;++trial) {
        for(float& x:input)
            x=trial==0 ? 0.0f : std::uniform_real_distribution<float>(-3,3)(rng);
        for (int b=0;b<8;++b) {
            auto v=input+256*b;
            float peak=0;
            for(int j=0;j<256;++j) peak=std::max(peak,std::abs(v[j]));
            round_trip(v,packed+256*b);
            for(int j=0;j<256;++j) {
                float a=peak ? std::nearbyint(v[j]*(16383.f/peak))*(peak/16383.f) : 0;
                if(a!=packed[b*256+j]) throw std::runtime_error("A15 packing mismatch");
            }
            auto p=bytes+b*144;
            uint16_t d=_cvtss_sh(.0031f,0), m=_cvtss_sh(.0027f,0);
            std::memcpy(p,&d,2);
            std::memcpy(p+2,&m,2);
            for (int j=4;j<144;++j) p[j]=Byte(rng());
        }
        double expected=0, bound=0;
        for(int i=0;i<2048;++i) {
            auto p=bytes+i/256*144;
            int j=i%256/32;
            int q=(p[16+j/2*32+i%32]>>(4*(j%2)))&15;
            int s=j<4 ? p[4+j]&63 : (p[8+j]&15)+((p[j]>>6)<<4);
            int z=j<4 ? p[8+j]&63 : (p[8+j]>>4)+((p[4+j]>>6)<<4);
            float weight=_cvtsh_ss(_cvtss_sh(.0031f,0))*q*s-_cvtsh_ss(_cvtss_sh(.0027f,0))*z;
            double term=double(weight)*input[i];
            expected+=term;
            bound+=std::abs(term);
        }
        float a=project<8,false>(bytes,input), b=project<8,true>(bytes,input);
        if(!(std::max(std::abs(a-expected),std::abs(b-expected))<1e-6*(1+bound)))
            throw std::runtime_error("incorrect Q4_K projection");
        changed|=a!=b;
    }
    if(!changed) throw std::runtime_error("inactive reduction control");
}
