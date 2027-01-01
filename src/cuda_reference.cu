#include "cuda_reference.hpp"
#include "cuda_common.cuh"
#include "dac.hpp"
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
    Device<float> a{capacity},b{capacity},c{capacity};
    static_assert(capacity>=max_frames*4*width*8);
    explicit Impl(const Model& m):model(m) {}

    const float* weight(const string& key,size_t n,bool prefix=false) {
        const auto& w=model["codec_weights/"+key];
        if (w.type!=1 || w.bytes<2*n || (!prefix && w.bytes!=2*n))
            throw std::runtime_error("incompatible reference encoder tensor: "+key);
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
        auto x=a.get(),z=b.get(),y=z+rows*width,u=y+rows*width*3;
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
        auto x=a.get(),z=b.get(),h=z+rows*width;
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
    Vec encode(std::span<const float> input) {
        if (input.empty() || input.size()>size_t(max_frames)*hop)
            throw std::invalid_argument("invalid reference length");
        int frames=int((input.size()+hop-1)/hop);
        int rows=frames*hop,channels=64;
        auto x=a.get(),y=b.get(),z=c.get();
        check(cudaMemcpyAsync(y,input.data(),input.size_bytes(),cudaMemcpyHostToDevice,s));
        check(cudaMemsetAsync(y+input.size(),0,(rows-input.size())*sizeof(float),s));
        convolution("encoder.block.0",y,x,rows,1,channels);
        int stage=0;
        auto bend=[&](const string& p,const float* src,float* dst) {
            int n=rows*channels;
            snake<<<blocks(n),256,0,s>>>(src,weight(p+".alpha",channels),dst,n,channels);
        };
        for (int step : {2,4,8,8}) {
            auto p="encoder.block."+to_string(++stage)+".block.";
            int r=0;
            for (int d : {1,3,9}) {
                auto q=p+to_string(r++)+".block.";
                bend(q+"0",x,y);
                convolution(q+"1",y,z,rows,channels,channels,d);
                bend(q+"2",z,y);
                convolution(q+"3",y,z,rows,channels,channels);
                add<<<blocks(rows*channels),256,0,s>>>(x,z,rows*channels);
            }
            bend(p+"3",x,y);
            convolution(p+"4",y,x,rows,channels,2*channels,1,step);
            rows/=step;
            channels*=2;
        }
        transformer("encoder.block.4.block.5",rows,4,512);
        bend("encoder.block.5",x,y);
        convolution("encoder.block.6",y,x,rows,width,width);
        for (int i=0;i<2;++i) {
            auto p="quantizer.downsample."+to_string(i);
            convolution(p+".0",x,y,rows,width,width,1,2);
            std::swap(a,b);
            x=a.get(); y=b.get();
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

CudaReference::CudaReference(const Model& m):impl_(std::make_unique<Impl>(m)) {}
CudaReference::~CudaReference()=default;
std::vector<Codes> CudaReference::encode(std::span<const float> audio) {
    auto latent=impl_->encode(audio);
    return Dac(impl_->model).quantize(latent);
}
} // namespace fd3
