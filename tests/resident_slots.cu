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
    Device<float> logits(256);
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
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
