#include "experts.hpp"
#include "cuda_common.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <ostream>

namespace fd3 {
namespace {
using gpu::check;
using Byte = unsigned char;
constexpr size_t projection = 512 * 8 * 144;
constexpr size_t stride = 3 * projection;

struct Selection {
    int slots[8];
    float probs[8];
};

// A warp owns a row. Each lane reads both nibbles at its position in
// each group pair and accumulates in FP32 without unpacking the bank.
template<int blocks>
__device__ float row_dot(const Byte* p, const float* x) {
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int i=0; i<blocks; ++i, p+=144, x+=256) {
        float d = __half2float(*reinterpret_cast<const __half*>(p));
        float m = __half2float(*reinterpret_cast<const __half*>(p+2));
        const Byte* s = p+4;
        #pragma unroll
        for (int g=0; g<8; ++g) {
            int a = g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
            int b = g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
            int v = (p[16+g/2*32+lane] >> (g%2*4)) & 15;
            sum += (v*(a*d)-b*m)*x[g*32+lane];
        }
    }
    for (int j=16; j; j/=2) sum += __shfl_down_sync(0xffffffff,sum,j);
    return sum;
}

__global__ void gated(const Byte* bank, Selection selection, const float* input, float* mid) {
    int j = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    auto gate = bank + size_t(selection.slots[blockIdx.y])*stride + j*8*144;
    float g = row_dot<8>(gate,input);
    float u = row_dot<8>(gate+projection,input);
    if (threadIdx.x%32==0) mid[blockIdx.y*512+j] = g/(1.f+expf(-g))*u;
}

__global__ void down(const Byte* bank, Selection selection, const float* mid, float* output) {
    int j = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    auto p = bank + size_t(selection.slots[blockIdx.y])*stride + 2*projection+j*2*144;
    float y = row_dot<2>(p,mid+blockIdx.y*512);
    if (threadIdx.x%32==0) output[blockIdx.y*2048+j] = selection.probs[blockIdx.y]*y;
}

__global__ void combine(float* output) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    float y = output[j];
    for (int k=1; k<8; ++k) y += output[k*2048+j];
    output[j] = y;
}

struct Pinned {
    Byte* ptr = nullptr;
    explicit Pinned(size_t bytes) { if (bytes) check(cudaMallocHost(&ptr,bytes)); }
    ~Pinned() { if (ptr) cudaFreeHost(ptr); }
};

struct Bank {
    const Byte* weights[3];
    std::unique_ptr<Byte[]> packed;
    int slot[256];
    int resident[256];
    uint64_t age[256]{};
    uint64_t calls=0, hits=0;
    Bank() {
        std::fill_n(slot,256,-1);
        std::fill_n(resident,256,-1);
    }
};
constexpr size_t workspace = 2048 + 512*8 + 2048*8;
} // namespace

size_t Experts::budget(const Model& model, int cpu_layers, int slots) {
    if (cpu_layers<0 || cpu_layers>40 || slots<0 || slots>256 || (cpu_layers<40 && slots<8))
        throw std::invalid_argument("invalid CPU prefix or expert capacity");
    for (int i=0; i<40; ++i)
        for (auto part : {"gate","up","down"}) {
            auto name = "model_weights/model.language_model.layers."+std::to_string(i)+
                        ".mlp.experts."+part+"_proj.weight";
            if (model[name].type!=12 || model[name].bytes!=256*projection)
                throw std::invalid_argument("hybrid experts require Q4_K: "+name);
        }
    return cpu_layers==40 ? 0 : (40-cpu_layers)*slots*stride + workspace*sizeof(float);
}

struct Experts::Impl {
    int cpu, capacity;
    Bank banks[40];
    gpu::Device<Byte> cache;
    gpu::Device<float> work;
    Pinned stage;
    cudaStream_t stream = nullptr;

    Impl(const Model& model, int cpu_layers, int slots) :
        cpu(cpu_layers), capacity(slots), cache((40-cpu)*capacity*stride),
        work(cpu<40 ? workspace : 0), stage(cpu<40 ? 8*stride : 0) {
        for (int i=0; i<40; ++i) {
            int k=0;
            for (auto part : {"gate","up","down"})
                banks[i].weights[k++] = model["model_weights/model.language_model.layers."+
                    std::to_string(i)+".mlp.experts."+part+"_proj.weight"].data;
            if (i<cpu) banks[i].packed=Experts::prepare(banks[i].weights);
        }
        if (cpu<40) check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Impl() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }

    void execute(int layer, const float* input, const int* ids, const float* probs, float* residual) {
        Bank& b = banks[layer];
        Byte* bank = cache.get() + size_t(layer-cpu)*capacity*stride;
        float* x = work.get();
        float* mid = x+2048;
        float* y = mid+8*512;
        check(cudaMemcpyAsync(x,input,2048*sizeof(float),cudaMemcpyHostToDevice,stream));
        Selection selection;
        // Protect all hits before evicting anything, including the final
        // selected ID. One completed call fences every slot and staging page.
        for (int j=0; j<8; ++j) {
            selection.probs[j]=probs[j];
            int slot=b.slot[ids[j]];
            if (slot>=0) {
                b.age[slot]=b.calls;
                ++b.hits;
            }
        }
        int misses[8], count=0;
        for (int j=0; j<8; ++j) {
            int& slot=b.slot[ids[j]];
            if (slot<0) {
                slot=int(std::min_element(b.age,b.age+capacity)-b.age);
                if (b.resident[slot]>=0) b.slot[b.resident[slot]]=-1;
                b.resident[slot]=ids[j];
                b.age[slot]=b.calls;
                misses[count++] = j;
            }
            selection.slots[j]=slot;
        }
        // Keep host staging bounded independently of cache size.
        #pragma omp parallel for if(count>0) schedule(static) num_threads(8)
        for (int k=0; k<count*3; ++k) {
            int j=misses[k/3];
            std::memcpy(stage.ptr+j*stride+(k%3)*projection,
                        b.weights[k%3]+ids[j]*projection,projection);
        }
        for (int i=0; i<count; ++i) {
            int j=misses[i];
            check(cudaMemcpyAsync(bank+selection.slots[j]*stride,stage.ptr+j*stride,stride,
                                  cudaMemcpyHostToDevice,stream));
        }
        gated<<<dim3(128,8),128,0,stream>>>(bank,selection,x,mid);
        down<<<dim3(512,8),128,0,stream>>>(bank,selection,mid,y);
        combine<<<8,256,0,stream>>>(y);
        check(cudaGetLastError());
        alignas(64) float out[2048];
        check(cudaMemcpyAsync(out,y,sizeof(out),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (int i=0; i<2048; ++i) residual[i]+=out[i];
    }
};

Experts::Experts(const Model& model, int cpu_layers, int slots) {
    budget(model,cpu_layers,slots);
    // The immutable GGUF remains live. Budget the additional CPU bank
    // against memory available *after* any model preload.
    const size_t bytes = size_t(cpu_layers)*256*FD3_HOST_Q3_PERCENT/100*3*4096*112;
    if (bytes) require_host_memory(bytes,"CPU expert repack");
    impl_=std::make_unique<Impl>(model,cpu_layers,slots);
}
Experts::~Experts() = default;

void Experts::add(int layer, const float* input, const int* ids, const float* probs, float* residual) {
    if (layer<0 || layer>=40) throw std::out_of_range("expert layer");
    for (int j=0; j<8; ++j)
        if (ids[j]<0 || ids[j]>=256) throw std::out_of_range("expert index");
    auto& b=impl_->banks[layer];
    ++b.calls;
    if (layer<impl_->cpu) host(b.weights,b.packed.get(),input,ids,probs,residual);
    else impl_->execute(layer,input,ids,probs,residual);
}

void Experts::report(std::ostream& out) const {
    out<<"host_q3_percent="<<FD3_HOST_Q3_PERCENT
#ifdef FD3_HOST_A8
       <<" activation_bits=8\n";
#else
       <<" activation_bits=15\n";
#endif
    for (int i=0;i<40;++i) {
        auto& b=impl_->banks[i];
        out<<"expert layer="<<i<<" calls="<<b.calls;
        if (i<impl_->cpu) out<<" device=cpu";
        else out<<" device=cuda slots="<<impl_->capacity<<" hits="<<b.hits
                <<" upload_bytes="<<(8*b.calls-b.hits)*stride;
        out<<'\n';
    }
}
} // namespace fd3
