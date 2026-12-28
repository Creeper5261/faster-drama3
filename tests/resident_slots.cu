#include "../src/cuda_common.cuh"
#include "../src/resident_slots.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>

int main() try {
    using namespace fd3::gpu;
    int devices=0;
    auto status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver) return 77;
    check(status);
    if (!devices) return 77;
    Device<float> logits(256), probabilities(8);
    Device<fd3::DispatchWire> control(1);
    Device<fd3::Dispatch> decision(1);
    Device<int> enabled(1);
    fd3::DispatchPolicy policy;
    if (policy.plan(FD3_BALANCE,true).cap!=5 || policy.plan(FD3_BALANCE,false).cap!=8) return 1;
    for (int i=0;i<120;++i) policy.observe(4,.44,.01);
    if (policy.plan(FD3_BALANCE,false).cap!=8 || policy.plan(FD3_GUARD_L2,false).min_misses!=3) return 1;
    for (int i=0;i<120;++i) policy.observe(4,.12,.08);
    if (policy.plan(FD3_BALANCE,false).cap!=4 || policy.plan(FD3_GUARD_L2,false).min_misses!=5) return 1;
    Device<int> table(256), picked(8);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        Graph graph;
        struct Abort {};
        try {
            graph.capture(stream, [] { throw Abort{}; });
            return 1;
        } catch (const Abort&) {}
        cudaStreamCaptureStatus state{};
        check(cudaStreamIsCapturing(stream, &state));
        if (state != cudaStreamCaptureStatusNone) return 1;
        graph.capture(stream, [&] { check(cudaMemsetAsync(picked.get(), 0, sizeof(int), stream)); });
        graph.launch(stream);
        check(cudaStreamSynchronize(stream));
    }
    check(cudaStreamDestroy(stream));
    std::mt19937 rng(17);
    for (int pass=0;pass<128;++pass) {
        std::array<float,256> scores;
        std::array<int,256> map, order;
        std::iota(order.begin(),order.end(),0);
        for (int i=0;i<256;++i) {
            // Include ties within lanes, across warps of IDs, signed zeros,
            // fully cold banks, and arbitrary global (non-layer-local) offsets.
            scores[i]=pass==0 ? 0.f : pass==1 ? (i%2 ? 0.f : -0.f) :
                pass==2 ? float(i%32) : float(int(rng()%(pass+1))-64);
            map[i]=pass==3 || (pass>=4 && rng()%3) ? -1 : 2560-i;
        }
        std::partial_sort(order.begin(),order.begin()+8,order.end(),[&](int a,int b) {
            return scores[a]==scores[b] ? a>b : scores[a]>scores[b];
        });
        check(cudaMemcpy(logits.get(),scores.data(),sizeof(scores),cudaMemcpyHostToDevice));
        check(cudaMemcpy(table.get(),map.data(),sizeof(map),cudaMemcpyHostToDevice));
        resident_slots<<<1,32>>>(logits.get(),table.get(),picked.get());
        std::array<int,8> result;
        check(cudaMemcpy(result.data(),picked.get(),sizeof(result),cudaMemcpyDeviceToHost));
        for (int i=0;i<8;++i) if (result[i]!=map[order[i]]) {
            std::fprintf(stderr,"resident rank mismatch on pass %d, rank %d\n",pass,i);
            return 1;
        }
        resident_slots<false,true><<<1,32>>>(logits.get(),table.get(),picked.get(),nullptr,
                                              nullptr,nullptr,probabilities.get());
        std::array<float,8> probs, expected;
        check(cudaMemcpy(probs.data(),probabilities.get(),sizeof(probs),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(result.data(),picked.get(),sizeof(result),cudaMemcpyDeviceToHost));
        float total=0;
        for (int i=0;i<8;++i)
            total+=(expected[i]=fd3::rounded_exp(scores[order[i]]-scores[order[0]]));
        for (int i=0;i<8;++i)
            if (result[i]!=map[order[i]] || probs[i]!=expected[i]/total) return 1;
        fd3::Dispatch plan{pass%9,3+pass%3};
        check(cudaMemcpy(decision.get(),&plan,sizeof(plan),cudaMemcpyHostToDevice));
        fd3::DispatchWire wire{256,-1};
        check(cudaMemcpy(control.get(),&wire,sizeof(wire),cudaMemcpyHostToDevice));
        int* predicate=pass%4 ? enabled.get() : nullptr;
        resident_slots<true><<<1,32>>>(logits.get(),table.get(),picked.get(),decision.get(),control.get(),predicate);
        check(cudaMemcpy(&wire,control.get(),sizeof(wire),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(result.data(),picked.get(),sizeof(result),cudaMemcpyDeviceToHost));
        int count=0;
        unsigned mask=0;
        for (int i=0;i<8;++i) {
            int slot=map[order[i]];
            if (count==plan.cap) slot=-1;
            if (slot>=0) { ++count; mask|=1u<<i; }
            if (result[i]!=slot) return 1;
        }
        if (wire.mask!=mask || wire.read!=int(predicate && 8-count>=plan.min_misses)) return 1;
        if (predicate) {
            int device_read;
            check(cudaMemcpy(&device_read,predicate,sizeof(int),cudaMemcpyDeviceToHost));
            if (wire.read!=device_read) return 1;
        }
    }
    check(cudaMemset(logits.get(),0xff,256*sizeof(float)));
    resident_slots<false,true><<<1,32>>>(logits.get(),table.get(),picked.get(),nullptr,
                                          nullptr,nullptr,probabilities.get());
    float invalid=0;
    check(cudaMemcpy(&invalid,probabilities.get(),sizeof(float),cudaMemcpyDeviceToHost));
    if (!std::isnan(invalid)) return 1;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
