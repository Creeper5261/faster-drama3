#include "cuda_dac.hpp"
#include "audio_device.cuh"
#include "cuda_common.cuh"
#include "dac.hpp"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <unordered_map>

namespace fd3 {
namespace {
using gpu::check;
using gpu::Device;
using std::string;
using std::to_string;
constexpr int width = 1024, chunk = 8, window = 128;
constexpr int ring = window + chunk;
constexpr int capacity = chunk * 2048 * 96;

void blas(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("DAC cuBLAS failure " + to_string(int(s)));
}
struct Stream {
    cudaStream_t value;
    Stream() { check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator cudaStream_t() const { return value; }
};
struct Handle {
    cublasHandle_t value;
    Handle() { blas(cublasCreate(&value)); }
    ~Handle() { cublasDestroy(value); }
};

__device__ float sum_block(float x) {
    __shared__ float part[8];
    int i = threadIdx.x;
    for (int s = 16; s; s >>= 1) x += __shfl_down_sync(0xffffffff, x, s);
    __syncthreads();
    if (!(i % 32)) part[i/32] = x;
    __syncthreads();
    float v = 0;
    for (int j = 0; j < blockDim.x/32; ++j) v += part[j];
    return v;
}

__global__ void norm(const float* x, float* y, const half* gain, const half* bias) {
    int start = blockIdx.x * width + threadIdx.x;
    float v[4], mean = 0, power = 0;
    for (int i = 0; i < 4; ++i) {
        v[i] = x[start + i*256];
        mean += v[i];
    }
    mean = bias ? sum_block(mean) / width : 0;
    for (float& a : v) {
        a -= mean;
        power += a*a;
    }
    float scale = rsqrtf(sum_block(power)/width + (bias ? 1e-6f : 1e-5f));
    for (int i = 0; i < 4; ++i) {
        int c = threadIdx.x + i*256;
        y[start + i*256] = v[i]*scale*float(gain[c]) + (bias ? float(bias[c]) : 0.f);
    }
}

__global__ void cast(const float* x, half* y, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __float2half(x[i]);
}
__global__ void activate(float* x, const float* up, const half* bias) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    float a = x[i];
    if (up) x[i] = a*up[i]/(1+expf(-a));
    else {
        a += float(bias[i%4096]);
        x[i] = a*.5f*(1+erff(a*.70710678118f));
    }
}
__global__ void residual(float* x, const float* y, const half* scale, const half* bias) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    x[i] += (y[i] + (bias ? float(bias[i%width]) : 0.f)) * float(scale[i%width]);
}

// Append a complete chunk before reading it. The extra eight ring entries
// protect every query's causal context even at a wraparound.
__global__ void append(float* qkv, float* kv, int pos) {
    int t = blockIdx.x, j = threadIdx.x*2;
    float s,c;
    sincosf(float(pos+t)/powf(10000.f, float(j%64)/64), &s,&c);
    qkv += t*3*width;
    kv += ((pos+t)%ring)*2*width;
    for (int i=j; i<width; i+=512) {
        float a=qkv[i], b=qkv[i+1];
        qkv[i]=a*c-b*s;
        qkv[i+1]=a*s+b*c;
        a=qkv[i+width];
        b=qkv[i+width+1];
        kv[i]=a*c-b*s;
        kv[i+1]=a*s+b*c;
        kv[i+width]=qkv[i+2*width];
        kv[i+width+1]=qkv[i+2*width+1];
    }
}
__global__ void attend(const float* qkv, const float* kv, float* y, int pos) {
    __shared__ float scores[window];
    int t=blockIdx.x/16, h=blockIdx.x%16*64, i=threadIdx.x;
    int begin=max(0,pos+t-window+1), n=pos+t-begin+1;
    float score=0;
    if (i<n) {
        const float* k=kv+((begin+i)%ring)*2*width+h;
        for (int j=0; j<64; ++j) score+=k[j]*qkv[t*3*width+h+j];
    }
    scores[i]=score*.125f;
    __syncthreads();
    float peak=scores[0];
    for (int j=1; j<n; ++j) peak=fmaxf(peak,scores[j]);
    __syncthreads();
    float e=i<n ? expf(score*.125f-peak) : 0;
    scores[i]=e/sum_block(e);
    __syncthreads();
    if (i<64) {
        float a=0;
        for (int j=0; j<n; ++j)
            a+=scores[j]*kv[((begin+j)%ring)*2*width+width+h+i];
        y[t*width+h+i]=a;
    }
}

__device__ float snake_value(float v, float a) {
    float s=sinf(a*v);
    return v+s*s/(a+1e-9f);
}
__global__ void snake(const float* x, float* y, const half* alpha, int channels) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    y[i]=snake_value(x[i],float(alpha[i%channels]));
}

// One dilation phase per tile. Compute Snake once per source sample in the
// tile (plus a six-row halo), rounding at the same point as im2col.
constexpr int tile_rows=32;
__global__ void pack_residual(const float* x, const float* history, half* packed, const half* alpha,
                              int n, int channels, int d, int cursor) {
    __shared__ half slab[(tile_rows+6)*32];
    int c0=blockIdx.x*32;
    int t0=blockIdx.y*tile_rows*d+blockIdx.z;
    if (t0>=n) return;
    for (int i=threadIdx.x;i<(tile_rows+6)*32;i+=blockDim.x) {
        int c=c0+i%32;
        int t=t0+(i/32-6)*d;
        if (t>=n) continue;
        float v=t<0 ? history[((cursor+t+6*d)%(6*d))*channels+c]
                    : snake_value(x[t*channels+c],float(alpha[c]));
        slab[i]=__float2half(v);
    }
    __syncthreads();
    constexpr int row=32*7;
    for (int i=threadIdx.x;i<tile_rows*row;i+=blockDim.x) {
        int t=t0+i/row*d;
        if (t<n) packed[(t*channels+c0)*7+i%row]=slab[(i/row+i%7)*32+i%row/7];
    }
}
__global__ void pack_pointwise(const float* x, half* packed, const half* alpha, const half* bias, int channels) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int c=i%channels;
    packed[i]=__float2half(snake_value(x[i]+float(bias[c]),float(alpha[c])));
}

// im2col in GGUF's [input channel, kernel tap] order. For a transposed
// convolution, each output phase is packed once as a separate output row.
__global__ void columns(const float* x, const float* history, half* packed,
                        int count, int channels, int taps, int cursor, bool transposed) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=count) return;
    int row=i/taps, k=i%taps, past=taps-1;
    int t=row/channels - (transposed ? k : taps-1-k);
    int c=row%channels;
    packed[i]=t<0 ? history[((cursor+t+past)%past)*channels+c] : x[t*channels+c];
}
__global__ void remember(const float* x, float* history, int n, int channels, int past, int cursor, const half* alpha) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=min(n,past)*channels) return;
    int t=max(0,n-past)+i/channels;
    float v=x[t*channels+i%channels];
    history[((cursor+t)%past)*channels+i%channels]=alpha ? snake_value(v,float(alpha[i%channels])) : v;
}
__global__ void depthwise(const float* x, float* y, const float* history, int cursor,
                          const half* w, const half* b) {
    int i=blockIdx.x*blockDim.x + threadIdx.x, c=i%width;
    float v=b[c];
    for (int k=0; k<7; ++k) {
        int t=i/width+k-6;
        v+=float(w[c*7+k])*(t<0 ? history[((cursor+t+6)%6)*width+c] : x[t*width+c]);
    }
    y[i]=v;
}
__global__ void finish(float* y, const half* b, int channels, const float* skip) {
    int i=blockIdx.x*blockDim.x + threadIdx.x;
    float v=y[i]+float(b[i%channels]);
    y[i]=channels==1 ? tanhf(v) : (skip ? v+skip[i] : v);
}
} // namespace

struct CudaDac::Impl {
    const Model& model;
    Dac rvq;
    Stream stream;
    Handle handle;
    Device<float> a{capacity}, b{capacity}, c{capacity}, kv{8*ring*2*width};
    Device<half> packed{7*capacity};
    using Parameters = std::unordered_map<string, Device<half>>;
    std::shared_ptr<Parameters> weights;
    bool sealed = false;
    struct Tail {
        int cursor;
        int size;
        Device<float> data;
    };
    std::unordered_map<string, Tail> tails;
    int pos = 0;

    explicit Impl(const Model& m, std::shared_ptr<Parameters> shared = {})
        : model(m), rvq(m), weights(shared ? shared : std::make_shared<Parameters>()), sealed(bool(shared)) {
        blas(cublasSetStream(handle.value,stream));
        // Materialize and validate all decoder projections before serving
        // any audio. Reset clears convolution history; position masks old KV.
        decode({Codes{}});
        sealed = true;
        reset();
    }

    void reset() {
        pos = 0;
        for (auto& [_,tail] : tails) {
            tail.cursor = 0;
            check(cudaMemsetAsync(tail.data.get(), 0, tail.size*sizeof(float),stream));
        }
    }

    const half* weight(const string& name, int elements, int phases=1, int outputs=0, int taps=0) {
        const auto& bank = *weights;
        if (auto it = bank.find(name); it != bank.end()) return it->second.get();
        if (sealed) throw std::logic_error("unexpected decoder projection: " + name);
        auto& t = model["codec_weights/"+name];
        if (t.type != 1 || t.bytes != elements*sizeof(half))
            throw std::runtime_error("Expected FP16 DAC tensor " + name);
        Device<half> dst(elements);
        if (phases == 1) check(cudaMemcpyAsync(dst.get(), t.data, t.bytes, cudaMemcpyHostToDevice,stream));
        else {
            std::vector<uint16_t> tmp(elements);
            auto src = reinterpret_cast<const uint16_t*>(t.data);
            int inputs = elements/(phases*outputs*taps);
            for (int i=0; i<inputs; ++i)
                for (int o=0; o<outputs; ++o)
                    for (int k=0; k<taps; ++k)
                        for (int p=0; p<phases; ++p)
                            tmp[((p*outputs+o)*inputs+i)*taps+k] = *src++;
            check(cudaMemcpyAsync(dst.get(), tmp.data(), t.bytes, cudaMemcpyHostToDevice,stream));
            check(cudaStreamSynchronize(stream));
        }
        return weights->emplace(name,std::move(dst)).first->second.get();
    }

    void project(const half* w, float* y, int n, int in, int out) {
        float alpha=1, beta=0;
        blas(cublasGemmEx(handle.value,CUBLAS_OP_T,CUBLAS_OP_N,out,n,in,&alpha,
                          w,CUDA_R_16F,in,packed.get(),CUDA_R_16F,in,&beta,y,CUDA_R_32F,out,
                          CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    void linear(const string& p, const float* x, float* y, int n, int in, int out) {
        cast<<<n*in/256,256,0,stream>>>(x,packed.get(),n*in);
        project(weight(p+".weight",in*out),y,n,in,out);
    }

    void post(int n) {
        string base = "quantizer.post_module.";
        float *x=a.get(), *q=b.get(), *z=c.get();
        for (int l=0; l<8; ++l) {
            string p=base+"layers."+to_string(l)+".";
            float* cache=kv.get()+l*ring*2*width;
            norm<<<n,256,0,stream>>>(x,z,weight(p+"attention_norm.weight",width),nullptr);
            linear(p+"attention.wqkv",z,q,n,width,3*width);
            append<<<n,256,0,stream>>>(q,cache,pos);
            attend<<<n*16,128,0,stream>>>(q,cache,z,pos);
            linear(p+"attention.wo",z,q,n,width,width);
            residual<<<n*4,256,0,stream>>>(x,q,weight(p+"attention_layer_scale.gamma",width),nullptr);
            norm<<<n,256,0,stream>>>(x,z,weight(p+"ffn_norm.weight",width),nullptr);
            linear(p+"feed_forward.w1",z,q,n,width,3072);
            project(weight(p+"feed_forward.w3.weight",3072*width),z,n,width,3072);
            activate<<<n*12,256,0,stream>>>(q,z,nullptr);
            linear(p+"feed_forward.w2",q,z,n,3072,width);
            residual<<<n*4,256,0,stream>>>(x,z,weight(p+"ffn_layer_scale.gamma",width),nullptr);
        }
        norm<<<n,256,0,stream>>>(x,x,weight(base+"norm.weight",width),nullptr);
        pos += n;
    }

    Tail& history(const string& p, int size) {
        if (auto i=tails.find(p); i!=tails.end()) return i->second;
        Tail h{0,size,Device<float>(size)};
        if (size) check(cudaMemsetAsync(h.data.get(),0,sizeof(float)*size,stream));
        return tails.emplace(p,std::move(h)).first->second;
    }
    void retain(Tail& h, const float* x, int n, int channels, const half* alpha=nullptr) {
        int past=h.size/channels;
        if (!past) return;
        remember<<<(std::min(n,past)*channels+255)/256,256,0,stream>>>(x,h.data.get(),n,channels,past,h.cursor,alpha);
        h.cursor=(h.cursor+n)%past;
    }

    void conv(const string& p, const float* x, float* y, int n, int in, int out,
              int taps, int stride=1) {
        int count=n*in*taps;
        Tail& h=history(p,in*(taps-1));
        columns<<<(count+255)/256,256,0,stream>>>(x,h.data.get(),packed.get(),count,in,taps,h.cursor,stride>1);
        retain(h,x,n,in);
        auto w=weight(p+".conv.weight",in*taps*out*stride,stride,out,taps);
        project(w,y,n,in*taps,out*stride);
        finish<<<n*stride*out/256,256,0,stream>>>(y,weight(p+".conv.bias",out),out,nullptr);
    }

    void residual_block(const string& q, const float* x, float* y, float* z, int n, int channels, int d) {
        string first=q+"1", second=q+"3";
        auto alpha=weight(q+"0.alpha",channels);
        Tail& h=history(first,channels*6*d);
        // All four residual stages (768, 384, 192, 96 channels) have full tiles.
        dim3 grid(channels/32,(n+tile_rows*d-1)/(tile_rows*d),d);
        pack_residual<<<grid,256,0,stream>>>(x,h.data.get(),packed.get(),alpha,n,channels,d,h.cursor);
        retain(h,x,n,channels,alpha);
        project(weight(first+".conv.weight",channels*channels*7),z,n,channels*7,channels);
        pack_pointwise<<<n*channels/256,256,0,stream>>>(
            z,packed.get(),weight(q+"2.alpha",channels),weight(first+".conv.bias",channels),channels);
        project(weight(second+".conv.weight",channels*channels),y,n,channels,channels);
        finish<<<n*channels/256,256,0,stream>>>(y,weight(second+".conv.bias",channels),channels,x);
    }

    void upsample(const string& p, int n) {
        float *x=a.get(), *h=b.get(), *y=c.get();
        conv(p+".0",x,h,n,width,width,1,2);
        n*=2;
        string q=p+".1";
        Tail& tail=history(q,6*width);
        depthwise<<<n*4,256,0,stream>>>(h,x,tail.data.get(),tail.cursor,
            weight(q+".dwconv.conv.weight",7*width),weight(q+".dwconv.conv.bias",width));
        retain(tail,h,n,width);
        norm<<<n,256,0,stream>>>(x,x,weight(q+".norm.weight",width),weight(q+".norm.bias",width));
        linear(q+".pwconv1",x,y,n,width,4096);
        activate<<<n*16,256,0,stream>>>(y,nullptr,weight(q+".pwconv1.bias",4096));
        linear(q+".pwconv2",y,x,n,4096,width);
        residual<<<n*4,256,0,stream>>>(h,x,weight(q+".gamma",width),weight(q+".pwconv2.bias",width));
        std::swap(a,b);
    }

    Vec decode(const std::vector<Codes>& frames) {
        if (frames.empty()) return {};
        if (frames.size()>chunk) throw std::invalid_argument("DAC expects up to eight frames");
        int n=int(frames.size());
        Vec host(n*2048);
        for (int i=0; i<n; ++i) {
            auto z=rvq.latent(frames[i]);
            std::copy(z.begin(),z.end(),host.begin()+i*width);
        }
        check(cudaMemcpyAsync(a.get(),host.data(),n*width*sizeof(float),cudaMemcpyHostToDevice,stream));
        post(n);
        upsample("quantizer.upsample.0",n);
        upsample("quantizer.upsample.1",n*2);
        n*=4;
        float *x=b.get(), *y=a.get(), *z=c.get();
        int channels=1536;
        conv("decoder.model.0",y,x,n,width,channels,7);
        int stage=0;
        for (int stride : {8,8,4,2}) {
            string p="decoder.model."+to_string(++stage)+".block.";
            snake<<<n*channels/256,256,0,stream>>>(x,y,weight(p+"0.alpha",channels),channels);
            conv(p+"1",y,x,n,channels,channels/2,2,stride);
            channels/=2;
            n*=stride;
            int block=1;
            for (int d : {1,3,9}) {
                string q=p+to_string(++block)+".block.";
                residual_block(q,x,y,z,n,channels,d);
                std::swap(x,y);
            }
        }
        snake<<<n*channels/256,256,0,stream>>>(x,y,weight("decoder.model.5.alpha",channels),channels);
        conv("decoder.model.6",y,x,n,channels,1,7);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host.data(),x,n*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        return host;
    }
};

CudaDac::CudaDac(const Model& model) : device_(gpu::audio_device()) {
    gpu::AudioScope scope(device_);
    impl_=std::make_unique<Impl>(model);
}
CudaDac::CudaDac(CudaDac& source, ShareWeights)
    : device_(source.device_) {
    gpu::AudioScope scope(device_);
    impl_=std::make_unique<Impl>(source.impl_->model,source.impl_->weights);
}
CudaDac::~CudaDac() {
    gpu::release_audio(device_,impl_);
}
void CudaDac::reset() {
    gpu::AudioScope scope(device_);
    impl_->reset();
}
Vec CudaDac::decode(const std::vector<Codes>& frames) {
    gpu::AudioScope scope(device_);
    return impl_->decode(frames);
}
size_t CudaDac::budget(const Model&, size_t) {
    // Fixed decoder: 384 MiB FP16, 48 MiB activations and history,
    // with additional headroom for cuBLAS workspace and allocator rounding.
    return 464ull << 20;
}
} // namespace fd3
