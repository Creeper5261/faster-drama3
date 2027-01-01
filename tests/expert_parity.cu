#include "cuda_common.cuh"
#include "expert_quant.cuh"
#include "expert_math.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace fd3::gpu;
using Byte = unsigned char;

template<bool q8,int lanes=32,bool interleave=false>
__global__ void evaluate(const Byte* weights,const Activation* inputs,float* output) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/lanes;
    auto w=weights+8*(q8 ? 272 : 144)*i;
    float gate=row_dot<8,false,q8,lanes,interleave>(w,inputs+8*i);
    float down=row_dot<2,false,q8,lanes,interleave>(w,inputs+8*i);
    float other;
    float paired=row_dot<8,true,q8,lanes,interleave>(w,inputs+8*i,inputs+8*(i^1),&other);
    if (threadIdx.x%lanes==0) {
        output[5*i]=gate;
        output[5*i+1]=down;
        output[5*i+2]=fd3::expert_activation(gate,down);
        output[5*i+3]=paired;
        output[5*i+4]=other;
    }
}

int project_cuda(const Byte* w,const float* x,float* out,int count,bool q8) {
    int devices=0;
    auto status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver) return 77;
    check(status);
    if (!devices) return 77;
    int bytes=count*8*(q8 ? 272 : 144);
    Device<Byte> weights(bytes);
    Device<Activation> packed(count*8);
    Device<float> input(count*2048), result(count*5);
    check(cudaMemcpy(weights.get(),w,bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(input.get(),x,count*2048*sizeof(float),cudaMemcpyHostToDevice));
    pack_activation<<<count*8,64>>>(input.get(),packed.get(),nullptr);
    if (q8) evaluate<true><<<count/4,128>>>(weights.get(),packed.get(),result.get());
    else evaluate<false><<<count/4,128>>>(weights.get(),packed.get(),result.get());
    check(cudaGetLastError());
    check(cudaMemcpy(out,result.get(),count*5*sizeof(float),cudaMemcpyDeviceToHost));
    if (!q8) {
        // Each half warp reads a different row and a different activation.
        // Poison the output so a missing store cannot reuse the full-warp value.
        std::vector<float> narrow(count*5);
        auto size=narrow.size()*sizeof(float);
        for (bool interleave:{false,true}) {
            check(cudaMemset(result.get(),0xff,size));
            if (interleave) {
                pack_activation<true><<<count*8,64>>>(input.get(),packed.get(),nullptr);
                evaluate<false,16,true><<<count/4,64>>>(weights.get(),packed.get(),result.get());
            } else {
                evaluate<false,16><<<count/4,64>>>(weights.get(),packed.get(),result.get());
            }
            check(cudaGetLastError());
            check(cudaMemcpy(narrow.data(),result.get(),size,cudaMemcpyDeviceToHost));
            if (std::memcmp(out,narrow.data(),size)) {
                std::fprintf(stderr,"Q4_K half-warp dot differs from full warp (interleave=%d)\n",interleave);
                return 1;
            }
        }
    }
    return 0;
}
