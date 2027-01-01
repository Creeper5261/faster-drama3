#include "cuda_reference.hpp"
#include "cuda_common.cuh"
#include "dac.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <string>
#include <unordered_map>

namespace fd3 {
namespace {
using gpu::Device;
using gpu::check;
using std::string;
using std::to_string;

constexpr int width=1024, hop=2048;
constexpr size_t capacity=CudaReference::max_frames*hop*64;
constexpr int blocks(int n) { return (n+255)/256; }

__global__ void expand_half(const half* input,float* output,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) output[i]=__half2float(input[i]);
}

// Time-major causal convolution. Linear projections use the same order
// with one tap. Accumulate one FP32 chain per output, including the tail.
template<bool linear>
__global__ void project(const float* x, const float* w, const float* bias, float* y,
                        int rows,int in,int out,int taps,int dilation,int step) {
    __shared__ float a[16][65], b[16][65];
    int tid=threadIdx.x, i=tid/16, j=tid%16;
    int row=blockIdx.y*64, col=blockIdx.x*64;
    float acc[4][4]={};
    // Encoder channel counts are multiples of 16. Keep a tile within
    // one tap so neither the input nor the tap needs an integer divide.
    for (int tap=0;tap<taps;++tap) {
        int delta=linear ? 0 : step-1-tap*dilation;
        for (int p=0;p<in;p+=16) {
            int c=p+j;
            #pragma unroll
            for (int t=0;t<64;t+=16) {
                int r=row+i+t, o=col+i+t;
                int src=r*step+delta;
                a[j][i+t]=(r<rows && src>=0) ? x[src*in+c] : 0.f;
                b[j][i+t]=w[linear ? o*in+c : (o*in+c)*taps+taps-1-tap];
            }
            __syncthreads();
            #pragma unroll
            for (int k=0;k<16;++k) {
                #pragma unroll
                for (int r=0;r<4;++r)
                    #pragma unroll
                    for (int u=0;u<4;++u)
                        acc[r][u]=__fmaf_rn(a[k][i+16*r],b[k][j+16*u],acc[r][u]);
            }
            __syncthreads();
        }
    }
    for (int r=0;r<4;++r) if (row+i+16*r<rows) {
        for (int u=0;u<4;++u) {
            int o=col+j+16*u;
            y[(row+i+16*r)*out+o]=linear ? acc[r][u] : acc[r][u]+bias[o];
        }
    }
}
__global__ void mono(const float* x,const float* w,const float* bias,float* y,int rows) {
    int t=blockIdx.x*4+threadIdx.x/64,c=threadIdx.x%64;
    if (t>=rows) return;
    float v=0;
    for (int k=0;k<7;++k)
        v=__fmaf_rn(t>=k ? x[t-k] : 0.f,w[c*7+6-k],v);
    y[t*64+c]=v+bias[c];
}
__global__ void snake(const float* x,const float* gain,float* y,int n,int channels) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float g=gain[i%channels],v=x[i];
    float z=float(sin(double(v*g)));
    y[i]=v+z*z/(g+1e-9f);
}
__global__ void add(float* x,const float* y,int n,const float* scale=nullptr,
                    const float* bias=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) x[i]=scale ? __fmaf_rn(scale[i%width],y[i]+(bias ? bias[i%width] : 0.f),x[i]) : x[i]+y[i];
}
// Fetch a full row cooperatively. Keep the reference encoder's serial
// FP32 sums in channel order, even when the result overwrites the input.
__global__ void normalize(const float* x,float* y,const float* gain,const float* bias) {
    __shared__ float values[width],mean,scale;
    x+=blockIdx.x*width;
    y+=blockIdx.x*width;
    for (int i=threadIdx.x;i<width;i+=blockDim.x) values[i]=x[i];
    __syncthreads();
    if (!threadIdx.x) {
        float m=0.f;
        if (bias) {
            #pragma unroll 16
            for (int c=0;c<width;++c) m+=values[c];
            m/=width;
        }
        float power=0.f;
        #pragma unroll 16
        for (int c=0;c<width;++c) {
            float v=values[c]-m;
            power+=__fmul_rn(v,v);
        }
        mean=m;
        scale=1.f/sqrtf(power/width+(bias ? 1.e-6f : 1.e-5f));
    }
    __syncthreads();
    for (int i=threadIdx.x;i<width;i+=blockDim.x) {
        float v=values[i]-mean;
        y[i]=bias ? v*(gain[i]*scale)+bias[i] : (v*scale)*gain[i];
    }
}
__global__ void rotate(float* qkv,const float* rot) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    auto v=reinterpret_cast<float2*>(qkv+t*width*3)[j];
    float c=rot[t*64+(j%32)*2],s=rot[t*64+(j%32)*2+1];
    reinterpret_cast<float2*>(qkv+t*width*3)[j]=make_float2(c*v.x-s*v.y,s*v.x+c*v.y);
}
__global__ void attend(const float* qkv,float* out,int window) {
    __shared__ float scores[512];
    __shared__ float total;
    int t=blockIdx.y, h=blockIdx.x*64, lane=threadIdx.x;
    int start=max(0,t-window+1),n=t-start+1;
    const float* q=qkv+3*width*t+h;
    const float* kv=qkv+3*width*start+h+width;
    for (int i=lane;i<n;i+=blockDim.x) {
        float dot=0.f;
        for (int j=0;j<64;++j) dot+=__fmul_rn(q[j],kv[3*width*i+j]);
        scores[i]=dot*.125f;
    }
    __syncthreads();
    if (!lane) {
        float best=scores[0];
        for (int i=1;i<n;++i) best=fmaxf(best,scores[i]);
        total=best;
    }
    __syncthreads();
    for (int i=lane;i<n;i+=blockDim.x) scores[i]=float(exp(double(scores[i]-total)));
    __syncthreads();
    if (!lane) {
        float sum=0;
        for (int i=0;i<n;++i) sum+=scores[i];
        total=sum;
    }
    __syncthreads();
    if (lane<64) {
        float v=0;
        for (int i=0;i<n;++i) v=__fmaf_rn(scores[i]/total,kv[3*width*i+width+lane],v);
        out[t*width+h+lane]=v;
    }
}
__global__ void activate(float* gate,const float* up,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) gate[i]*=up[i]/(1.f+float(exp(-double(gate[i]))));
}
__global__ void depth(const float* x,float* y,const float* w,const float* bias) {
    int c=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    float v=bias[c];
    for (int k=0;k<=6 && k<=t;++k) v=__fmaf_rn(x[(t-k)*width+c],w[c*7+6-k],v);
    y[t*width+c]=v;
}
// Same eight independent FMA chains and final tree as Tensor::mul.
__global__ void pointwise(const float* x,const float* w,float* y,int in,int out,const float* bias) {
    int o=blockIdx.x*32+threadIdx.x/8,t=blockIdx.y,lane=threadIdx.x%8;
    float v=0;
    for (int c=lane;c<in;c+=8) v=__fmaf_rn(x[t*in+c],w[o*in+c],v);
    for (int i=4;i;i>>=1) v+=__shfl_down_sync(0xffffffff,v,i,8);
    if (!lane) {
        if (bias) {
            v+=bias[o];
            v=v*.5f*(1.f+float(erf(double(v*.70710678118f))));
        }
        y[t*out+o]=v;
    }
}
} // namespace

struct CudaReference::Impl {
    struct Stream {
        cudaStream_t s{};
        Stream(){ check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
        ~Stream(){ cudaStreamDestroy(s); }
    } stream;
    cudaStream_t s=stream.s;
    const Model& model;
    std::unordered_map<const Tensor*,Device<float>> weights;
    size_t weight_bytes=0;
    static constexpr size_t weight_limit=size_t(960)<<20;
    static_assert(3*capacity*sizeof(float)+weight_limit+(32u<<20)<=reservation);
    Device<float> storage;
    float *a,*b,*c;
    static constexpr size_t mib=(1u<<20)/sizeof(float);
    // First three stages: 3 x 12 MiB + 12 MiB joined output + 8 MiB weights.
    // Last stage: 3 x 12 MiB + 32 MiB weights. Transformer scratch spans
    // b and c. The final 9 MiB holds half staging, live bias and rotary data.
    static constexpr int tile=24;
    static constexpr size_t slab=tile*hop*64;
    static_assert(slab==12*mib && slab>=max_frames*32*512);
    static_assert(2*slab>=max_frames*4*width*7);
    static_assert(77*mib<=stream_floats);
    float* scratch;
    size_t weight_base=48*mib;
    explicit Impl(const Model& m,float* workspace=nullptr)
        : model(m), storage(workspace ? 0 : 3*capacity),
          a(workspace ? workspace : storage.get()), b(a+(workspace ? slab : capacity)),
          c(b+(workspace ? slab : capacity)), scratch(workspace) {}

    const float* upload(const Tensor& w,size_t n,bool rotary,bool bias) {
        // A convolution may request its bias in either argument order.
        // Rotary tables survive the full stack. Other weights are dead
        // after the preceding kernel on this stream.
        size_t start=rotary ? 76*mib : bias ? 76*mib+mib/2 : weight_base;
        size_t end=rotary ? 76*mib+mib/2 : bias ? 77*mib : 68*mib;
        if (n>end-start) throw std::runtime_error("oversized reference tensor");
        auto tmp=reinterpret_cast<half*>(scratch+68*mib);
        for (size_t i=0;i<n;) {
            int count=int(std::min(n-i,16*mib));
            check(cudaMemcpyAsync(tmp,w.data+i*sizeof(half),count*sizeof(half),cudaMemcpyHostToDevice,s));
            expand_half<<<blocks(count),256,0,s>>>(tmp,scratch+start+i,count);
            i+=count;
        }
        return scratch+start;
    }

    const float* weight(const string& key,size_t n,bool prefix=false) {
        const auto& w=model["codec_weights/"+key];
        if (w.type!=1 || w.bytes<2*n || (!prefix && w.bytes!=2*n))
            throw std::runtime_error("incompatible reference encoder tensor: "+key);
        if (scratch) return upload(w,n,prefix,key.ends_with(".bias"));
        auto it=weights.find(&w);
        if (it==weights.end()) {
            if (w.bytes>(weight_limit-weight_bytes)/2)
                throw std::runtime_error("reference encoder exceeds weight reservation");
            auto values=w.values();
            Device<float> device(values.size());
            // Pageable host staging may return before DMA finishes. Order the
            // first use on the encoder stream and retain values until complete.
            check(cudaMemcpyAsync(device.get(),values.data(),values.size()*sizeof(float),
                                  cudaMemcpyHostToDevice,s));
            check(cudaStreamSynchronize(s));
            it=weights.emplace(&w,std::move(device)).first;
            weight_bytes+=values.size()*sizeof(float);
        }
        return it->second.get();
    }
    void convolution(const string& p,const float* x,float* y,int rows,int in,int out,
                     int dilation=1,int step=1) {
        const auto& v=model["codec_weights/"+p+".conv.weight"];
        if (v.shape.size()!=3 || v.shape[0]!=size_t(out) || v.shape[1]!=size_t(in) ||
            !v.shape[2] || v.shape[2]>16 || rows%step || out%64)
            throw std::runtime_error("invalid reference convolution: "+p);
        int taps=int(v.shape[2]);
        auto w=weight(p+".conv.weight",out*in*taps);
        auto bias=weight(p+".conv.bias",out);
        if (in==1) {
            if (taps!=7 || out!=64) throw std::runtime_error("invalid mono encoder");
            mono<<<(rows+3)/4,256,0,s>>>(x,w,bias,y,rows);
        } else {
            project<false><<<dim3(out/64,(rows/step+63)/64),256,0,s>>>(
                x,w,bias,y,rows/step,in,out,taps,dilation,step);
        }
    }
    void linear(const string& p,const float* x,float* y,int rows,int in,int out) {
        project<true><<<dim3(out/64,(rows+63)/64),256,0,s>>>(
            x,weight(p+".weight",in*out),nullptr,y,rows,in,out,1,1,1);
    }
    void norm(const string& p,const float* x,float* y,int rows,bool center=false) {
        normalize<<<rows,128,0,s>>>(x,y,weight(p+".weight",width),
                                    center?weight(p+".bias",width):nullptr);
    }
    void transformer(const string& name,int rows,int layers,int window) {
        auto rot=weight(name+".freqs_cis",rows*64,true);
        auto x=a,z=b,y=z+rows*width,u=y+rows*width*3;
        int n=rows*width;
        for (int l=0;l<layers;++l) {
            auto p=name+".layers."+to_string(l)+".";
            norm(p+"attention_norm",x,z,rows);
            linear(p+"attention.wqkv",z,y,rows,width,3*width);
            rotate<<<dim3(4,rows),256,0,s>>>(y,rot);
            attend<<<dim3(16,rows),128,0,s>>>(y,z,window);
            linear(p+"attention.wo",z,y,rows,width,width);
            add<<<blocks(n),256,0,s>>>(x,y,n,weight(p+"attention_layer_scale.gamma",width));
            norm(p+"ffn_norm",x,z,rows);
            linear(p+"feed_forward.w1",z,y,rows,width,3*width);
            linear(p+"feed_forward.w3",z,u,rows,width,3*width);
            activate<<<blocks(n*3),256,0,s>>>(y,u,n*3);
            linear(p+"feed_forward.w2",y,z,rows,3*width,width);
            add<<<blocks(n),256,0,s>>>(x,z,n,weight(p+"ffn_layer_scale.gamma",width));
        }
        norm(name+".norm",x,x,rows);
    }
    void convnext(const string& p,int rows) {
        auto x=a,z=b,h=z+rows*width;
        depth<<<dim3(4,rows),256,0,s>>>(x,z,weight(p+".dwconv.conv.weight",7*width),
                                        weight(p+".dwconv.conv.bias",width));
        norm(p+".norm",z,z,rows,true);
        pointwise<<<dim3(128,rows),256,0,s>>>(z,weight(p+".pwconv1.weight",4*width*width),
                                              h,width,4*width,weight(p+".pwconv1.bias",4*width));
        pointwise<<<dim3(32,rows),256,0,s>>>(h,weight(p+".pwconv2.weight",4*width*width),
                                              z,4*width,width,nullptr);
        add<<<blocks(rows*width),256,0,s>>>(x,z,rows*width,weight(p+".gamma",width),
                                           weight(p+".pwconv2.bias",width));
    }
    void bend(const string& p,const float* src,float* dst,int rows,int channels) {
        int n=rows*channels;
        snake<<<blocks(n),256,0,s>>>(src,weight(p+".alpha",channels),dst,n,channels);
    }
    void front(std::span<const float> input,int frames) {
        int rows=frames*hop,channels=64;
        check(cudaMemcpyAsync(b,input.data(),input.size_bytes(),cudaMemcpyHostToDevice,s));
        check(cudaMemsetAsync(b+input.size(),0,(rows-input.size())*sizeof(float),s));
        convolution("encoder.block.0",b,a,rows,1,channels);
        for (int stage=1;stage<=3;++stage) {
            int step=1<<stage;
            downsample(stage,step,rows,channels);
            rows/=step;
            channels*=2;
        }
    }
    void downsample(int stage,int step,int rows,int channels) {
        auto x=a,y=b,z=c;
        auto p="encoder.block."+to_string(stage)+".block.";
        int r=0;
        for (int d : {1,3,9}) {
            auto q=p+to_string(r++)+".block.";
            bend(q+"0",x,y,rows,channels);
            convolution(q+"1",y,z,rows,channels,channels,d);
            bend(q+"2",z,y,rows,channels);
            convolution(q+"3",y,z,rows,channels,channels);
            add<<<blocks(rows*channels),256,0,s>>>(x,z,rows*channels);
        }
        bend(p+"3",x,y,rows,channels);
        convolution(p+"4",y,x,rows,channels,2*channels,1,step);
    }
    Vec encode(std::span<const float> input) {
        if (input.empty() || input.size()>size_t(max_frames)*hop)
            throw std::invalid_argument("invalid reference length");
        int frames=int((input.size()+hop-1)/hop);
        if (scratch) {
            // Hop-aligned tiles. Even at the 16-tap validation limit, the
            // first three causal stages see <= 6+15*(13+3+1)*(1+2+8)
            // previous samples. Discard overlap before running stage four.
            constexpr int halo=2, stride=tile-halo, features=32*512;
            auto joined=scratch+3*slab;
            for (int start=0;start<frames;start+=stride) {
                int past=start ? halo : 0;
                int n=std::min(stride,frames-start);
                size_t offset=(start-past)*hop;
                front(input.subspan(offset,std::min(input.size()-offset,size_t(n+past)*hop)),n+past);
                check(cudaMemcpyAsync(joined+start*features,a+past*features,n*features*sizeof(float),
                                      cudaMemcpyDeviceToDevice,s));
            }
            check(cudaMemcpyAsync(a,joined,frames*features*sizeof(float),cudaMemcpyDeviceToDevice,s));
            weight_base=3*slab;
        } else front(input,frames);
        downsample(4,8,frames*32,512);
        int rows=frames*4;
        auto x=a,y=b;
        transformer("encoder.block.4.block.5",rows,4,512);
        bend("encoder.block.5",x,y,rows,width);
        convolution("encoder.block.6",y,x,rows,width,width);
        for (int i=0;i<2;++i) {
            auto p="quantizer.downsample."+to_string(i);
            convolution(p+".0",x,y,rows,width,width,1,2);
            std::swap(a,b);
            x=a; y=b;
            rows/=2;
            convnext(p+".1",rows);
        }
        transformer("quantizer.pre_module",rows,8,128);
        check(cudaGetLastError());
        Vec latent(rows*width);
        check(cudaMemcpyAsync(latent.data(),x,latent.size()*sizeof(float),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        return latent;
    }
};

std::vector<Codes> CudaReference::encode_streamed(const Model& model,std::span<const float> audio,
                                                    std::span<float> scratch) {
    // Before first generation the plan has no lane allocations to borrow.
    Device<float> temporary(scratch.empty() ? stream_floats : 0);
    if (scratch.empty()) scratch={temporary.get(),stream_floats};
    if (scratch.size()<stream_floats) throw std::length_error("reference scratch too small");
    Impl encoder(model,scratch.data());
    try {
        auto latent=encoder.encode(audio);
        return Dac(model).quantize(latent);
    } catch (...) {
        // The next request may immediately reuse this same history.
        cudaStreamSynchronize(encoder.s);
        throw;
    }
}

CudaReference::CudaReference(const Model& m):impl_(std::make_unique<Impl>(m)) {}
CudaReference::~CudaReference()=default;
std::vector<Codes> CudaReference::encode(std::span<const float> audio) {
    auto latent=impl_->encode(audio);
    return Dac(impl_->model).quantize(latent);
}
} // namespace fd3
