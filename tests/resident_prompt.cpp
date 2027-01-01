#include "cuda_common.cuh"
#include "experts.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

int main() {
    using fd3::Experts;
    using fd3::gpu::Device;
    using fd3::gpu::check;
    int devices=0;
    auto status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver) return 77;
    check(status);
    if (!devices) return 77;

    constexpr int ranks=Experts::max_prompt_pairs, rows=ranks/8;
    constexpr size_t stride=3*fd3::expert_projection(false);
    Device<unsigned char> weights(256*stride);
    Device<int> table(256);
    Device<float> input(rows*2048), logits(rows*256), residual(rows*2048);
    Device<float> gate(rows), workspace(ranks*Experts::group_words);
    Device<unsigned> hits(1);
    std::mt19937 rng(17);
    std::vector<unsigned char> packed(stride);
    for (int id=0;id<256;++id) {
        if (id<8) {
            for (auto& byte:packed) byte=static_cast<unsigned char>(rng());
            for (size_t p=0;p<stride;p+=144) {
                packed[p+1]=4;
                packed[p+3]=8;
            }
        }
        auto dst=weights.get()+id*stride;
        if (id<8) check(cudaMemcpy(dst,packed.data(),stride,cudaMemcpyHostToDevice));
        else check(cudaMemcpy(dst,weights.get()+(id%8)*stride,stride,cudaMemcpyDeviceToDevice));
    }
    std::array<int,256> ids;
    std::iota(ids.begin(),ids.end(),0);
    std::shuffle(ids.begin(),ids.end(),rng);
    check(cudaMemcpy(table.get(),ids.data(),sizeof(ids),cudaMemcpyHostToDevice));
    std::vector<float> x(rows*2048), scores(rows*256), gold(x.size()), result(x.size());
    for (auto& v:x) v=(int(rng()%200)-100)*.01f;
    check(cudaMemcpy(input.get(),x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMemset(gate.get(),0,rows*sizeof(float)));

    // Repeated IDs may land on different ranks. Odd groups require a
    // single-row tail. Unrelated rows must never be paired.
    for (int n:{1,2,3,4,5,7,8,9,15,16,17,23,31,32}) for (int group:{1,2,3,32}) {
        std::fill(scores.begin(),scores.end(),-100.f);
        for (int i=0;i<n;++i)
            for (int k=0;k<8;++k) scores[i*256+8*(i/group)+(k+i)%8]=.2f*k;
        check(cudaMemcpy(logits.get(),scores.data(),scores.size()*sizeof(float),cudaMemcpyHostToDevice));
        const size_t bytes=n*2048*sizeof(float);
        for (bool pair:{false,true}) {
            check(cudaMemset(hits.get(),0,sizeof(unsigned)));
            check(cudaMemset(residual.get(),0,bytes));
            Experts::capture_group({weights.get(),false},table.get(),n,logits.get(),
                input.get(),residual.get(),workspace.get(),nullptr,pair,hits.get(),{gate.get(),input.get()});
            check(cudaMemcpy(pair?result.data():gold.data(),residual.get(),bytes,cudaMemcpyDeviceToHost));
        }
        unsigned pairs=0;
        check(cudaMemcpy(&pairs,hits.get(),sizeof(pairs),cudaMemcpyDeviceToHost));
        const unsigned expected=8*((n/group)*(group/2)+(n%group)/2);
        if (pairs!=expected || std::memcmp(result.data(),gold.data(),bytes) ||
            !std::all_of(result.begin(),result.begin()+n*2048,[](float x){ return std::isfinite(x); }) ||
            std::none_of(result.begin(),result.begin()+n*2048,[](float x){ return x!=0; })) {
            std::fprintf(stderr,"resident prompt mismatch at %d rows, group %d, %u/%u pairs\n",n,group,pairs,expected);
            return 1;
        }
    }
}
