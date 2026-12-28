#include "expert_math.hpp"
#include "expert_quant.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace fd3::expert_quant;

// Run the actual host and CUDA dot products on identical Q4_K blocks.
// A mismatch here matters even when the sampler happens to pick the same ID.
int project_cuda(const Byte*, const float*, float*, int);

int main() {
    // The old CPU-only expert path rounded these expf boundary cases
    // differently from double exp followed by conversion to float.
    if (fd3::expert_activation(0x1.a0170ep-3f,1.f)!=0x1.ca36aap-4f ||
        fd3::expert_activation(-0x1.00d2fp+2f,1.f)!=-0x1.23eb8p-4f ||
        fd3::expert_activation(-0x1.7974aep+2f,1.f)!=-0x1.089464p-6f) {
        std::fputs("expert activation lost cold-path rounding\n",stderr);
        return 1;
    }
    // Negative router deltas can straddle an FP32 rounding boundary.
    // Keep one result even when the system math libraries disagree.
    if (fd3::rounded_exp(0.f)!=1.f || fd3::rounded_exp(-128.f)!=0.f ||
        fd3::rounded_exp(-0x1.fcf7fcp+1f)!=0x1.33465ep-6f ||
        fd3::rounded_exp(-0x1.fab2ep+1f)!=0x1.38c5dp-6f) {
        std::fputs("router probability rounding changed\n",stderr);
        return 1;
    }
    constexpr int n=2048;
    std::mt19937 random(91);
    std::vector<Byte> weights(n*8*144);
    std::vector<float> x(n*2048), actual(n*3);
    for (auto& b:weights) b=Byte(random());
    for (size_t i=0;i<weights.size();i+=144) {
        uint16_t dm[]={_cvtss_sh(float(random()%127+1)/65536,0),
                       _cvtss_sh(float(random()%127+1)/4096,0)};
        std::memcpy(&weights[i],dm,sizeof dm);
    }
    for (size_t i=0;i<x.size();++i) {
        auto row=i/2048;
        x[i]=row%8==0 ? 0.f : row%8==1 ? -1.f : row%8==2 ? 1.f :
             row%8==3 ? (i%256==0 ? 16383.f : float(int(i%256)-128)+.5f) :
             float(int(random()%65535)-32767)/32768;
    }
    if (int result=project_cuda(weights.data(),x.data(),actual.data(),n)) return result;
    for (int row=0;row<n;++row) {
        Block<false> inputs[8];
        for (int i=0;i<8;++i) pack(inputs[i],x.data()+2048*row+256*i);
        auto w=weights.data()+8*144*row;
        float gate=avx2<8,false>(w,inputs);
        float down=avx2<2,false>(w,inputs);
        float expected[]={gate,down,fd3::expert_activation(gate,down)};
        for (int j=0;j<3;++j)
            if (std::bit_cast<unsigned>(expected[j])!=std::bit_cast<unsigned>(actual[3*row+j])) {
                std::fprintf(stderr,"row %d stage %d: %a vs %a\n",row,j,expected[j],actual[3*row+j]);
                return 1;
            }
    }
    return 0;
}
