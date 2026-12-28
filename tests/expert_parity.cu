#include "cuda_common.cuh"
#include "expert_quant.cuh"
#include "expert_math.hpp"

using namespace fd3::gpu;
using Byte = unsigned char;

__global__ void evaluate(const Byte* weights,const Activation* inputs,float* output) {
    int i=blockIdx.x*4+threadIdx.x/32;
    float gate=row_dot<8>(weights+8*144*i,inputs+8*i);
    float down=row_dot<2>(weights+8*144*i,inputs+8*i);
    if (threadIdx.x%32==0) {
        output[3*i]=gate;
        output[3*i+1]=down;
        output[3*i+2]=fd3::expert_activation(gate,down);
    }
}

int project_cuda(const Byte* w,const float* x,float* out,int count) {
    int devices=0;
    auto status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver) return 77;
    check(status);
    if (!devices) return 77;
    Device<Byte> weights(count*8*144);
    Device<Activation> packed(count*8);
    Device<float> input(count*2048), result(count*3);
    check(cudaMemcpy(weights.get(),w,count*8*144,cudaMemcpyHostToDevice));
    check(cudaMemcpy(input.get(),x,count*2048*sizeof(float),cudaMemcpyHostToDevice));
    pack_activation<<<count*8,64>>>(input.get(),packed.get(),nullptr);
    evaluate<<<count/4,128>>>(weights.get(),packed.get(),result.get());
    check(cudaGetLastError());
    check(cudaMemcpy(out,result.get(),count*3*sizeof(float),cudaMemcpyDeviceToHost));
    return 0;
}
