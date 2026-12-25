#include "cuda_backbone.hpp"
#include "cuda_common.cuh"
#include "experts.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <ostream>
#include <initializer_list>

namespace fd3 {
namespace {
using namespace gpu;
constexpr int width = 2048;
constexpr char root[] = "model_weights/model.language_model.";
__device__ float sum(float x) {
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
__device__ float sig(float x) { return 1.f/(1.f+__expf(-x)); }

// Preserve the GGUF Q8_0 block scales, separating them from the signed
// bytes at upload so neighboring lanes can read aligned words.
struct Matrix {
    Device<unsigned char> bytes;
    int rows, cols;
    // Stack projections sharing the same input in one launch, including
    // the two small delta heads which otherwise occupy only eight CTAs.
    void load(const Model& model,const std::string& prefix,int n,
              std::initializer_list<std::pair<const char*,int>> parts) {
        rows=0; cols=n;
        for (auto part:parts) rows+=part.second;
        std::vector<unsigned char> packed(rows*n/32*34);
        int block=0;
        for(auto [key,m]:parts) {
            const auto& t=model[prefix+key+".weight"];
            if (t.type!=8 || t.shape!=std::vector<size_t>{size_t(m),size_t(n)})
                throw std::runtime_error("expected Q8_0 projection "+prefix+key);
            for(int i=0;i<m*n/32;++i,++block) {
                std::copy_n(t.data+i*34+2,32,packed.data()+32*block);
                std::copy_n(t.data+i*34,2,packed.data()+rows*n+2*block);
            }
        }
        bytes=Device<unsigned char>(packed.size());
        check(cudaMemcpy(bytes.get(),packed.data(),packed.size(),cudaMemcpyHostToDevice));
    }
    void run(const float* x, float* out, cudaStream_t stream) const;
};
__global__ void project(const char4* w,const half* scale,const float4* input,float* out,int n) {
    int row=blockIdx.x*4+threadIdx.x/32;
    int lane=threadIdx.x%32;
    float acc=0;
    for (int j=lane;j<n;j+=32) {
        int idx=row*n+j;
        char4 a=w[idx];
        float4 b=input[j];
        acc+=(a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w)*__half2float(scale[idx/8]);
    }
    acc=sum(acc);
    if (!lane) out[row]=acc;
}
void Matrix::run(const float* x,float* out,cudaStream_t stream) const {
    project<<<rows/4,128,0,stream>>>(reinterpret_cast<char4*>(bytes.get()),
        reinterpret_cast<half*>(bytes.get()+rows*cols),reinterpret_cast<const float4*>(x),out,cols/4);
}
__global__ void route(const half* weights,const float* x,float* scores) {
    int row=blockIdx.x*4+threadIdx.x/32;
    float v=0;
    for(int j=threadIdx.x%32;j<width;j+=32) v+=__half2float(weights[row*width+j])*x[j];
    v=sum(v);
    if(threadIdx.x%32==0) scores[row]=v;
}
__global__ void norm(float* x,const float* add,const float* scale,float* out,
                     const float* source=nullptr,int* pos=nullptr,const int* time=nullptr) {
    __shared__ float s[8];
    int lane=threadIdx.x;
    if(source && !lane) *pos=*time;
    float v=0;
    for(int i=lane;i<width;i+=256) {
        if(source) x[i]=source[i];
        if(add) x[i]+=add[i];
        v+=x[i]*x[i];
    }
    v=sum(v);
    if(lane%32==0) s[lane/32]=v;
    __syncthreads();
    v=rsqrtf(sum(lane%32<8?s[lane%32]:0.f)/width+1.e-6f);
    for(int i=lane;i<width;i+=256) out[i]=x[i]*v*(1+scale[i]);
}
__global__ void filter(float* history,const float* coeff,float* qkv,int* pos) {
    int i=blockIdx.x*128+threadIdx.x;
    int t=*pos;
    history[(t%4)*8192+i]=qkv[i];
    float x=0;
    for(int j=0;j<4;++j) x+=history[((t+4-j)%4)*8192+i]*coeff[i*4+3-j];
    x*=sig(x);
    if(i<4096) {
        __shared__ float tmp[4];
        float s=sum(x*x);
        if(threadIdx.x%32==0) tmp[threadIdx.x/32]=s;
        __syncthreads();
        x*=rsqrtf(sum(threadIdx.x%32<4?tmp[threadIdx.x%32]:0.f)+1.e-6f);
    }
    qkv[i]=x;
}
__global__ void delta(float* state,const float* qkv,const float* a,const float* b,
                      const float* bias,const float* rate,float* y) {
    int row=blockIdx.x*4+threadIdx.x/32, h=row/128, lane=threadIdx.x%32;
    int base=(h/2)*128;
    float t=a[h]+bias[h];
    float decay=expf(-rate[h]*(fmaxf(t,0)+log1pf(expf(-fabsf(t)))));
    auto s=reinterpret_cast<float4*>(state+row*128);
    float4 v=s[lane], k=reinterpret_cast<const float4*>(qkv+base+2048)[lane];
    float4 q=reinterpret_cast<const float4*>(qkv+base)[lane];
    float d=sig(b[h])*(qkv[4096+row]-decay*sum(v.x*k.x+v.y*k.y+v.z*k.z+v.w*k.w));
    v={v.x*decay+d*k.x,v.y*decay+d*k.y,v.z*decay+d*k.z,v.w*decay+d*k.w};
    s[lane]=v;
    float z=sum(v.x*q.x+v.y*q.y+v.z*q.z+v.w*q.w);
    if(!lane) y[row]=z*rsqrtf(128.f);
}
__global__ void gate_delta(float* y,const float* z,const float* gain) {
    int i=blockIdx.x*128+threadIdx.x;
    __shared__ float tmp[4];
    float x=y[i], s=sum(x*x);
    if(i%32==0) tmp[threadIdx.x/32]=s;
    __syncthreads();
    y[i]=x*rsqrtf(sum(i%32<4?tmp[i%32]:0.f)/128+1.e-6f)*gain[threadIdx.x]*z[i]*sig(z[i]);
}
__global__ void rotary(float* qkv,const float* qs,const float* ks,float* kv,int* position) {
    int h=blockIdx.x, i=threadIdx.x, t=*position;
    float* head=qkv+(h<16?h*512:8192+(h-16)*256);
    float v=head[i];
    __shared__ float tmp[8], normed[256];
    float s=sum(v*v);
    if(i%32==0) tmp[i/32]=s;
    __syncthreads();
    v*=rsqrtf(sum(i%32<8?tmp[i%32]:0.f)/256+1.e-6f)*(1+(h<16?qs:ks)[i]);
    normed[i]=v;
    __syncthreads();
    if(i<64) {
        float angle=float(t)/powf(1.e7f,float(i%32)/32);
        v=v*cosf(angle)+(i<32?-1:1)*normed[i^32]*sinf(angle);
    }
    if(h<16) head[i]=v;
    else {
        int j=(h-16)*256+i;
        kv[t*1024+j]=v;
        kv[t*1024+512+j]=qkv[8704+j];
    }
}
__global__ void scores(const float* q,const float* kv,int* pos,float* logits,int cap) {
    int h=blockIdx.x, lane=threadIdx.x%32;
    for(int t=threadIdx.x/32;t<=*pos;t+=8) {
        float v=0;
        for(int j=lane;j<256;j+=32) v+=q[h*512+j]*kv[t*1024+h/8*256+j];
        v=sum(v);
        if(!lane) logits[h*cap+t]=v/16;
    }
}
__global__ void attend(const float* q,const float* kv,int* pos,const float* logits,int cap,float* y) {
    int h=blockIdx.x, i=threadIdx.x;
    const float* a=logits+h*cap;
    float peak=-INFINITY, total=0, v=0;
    for(int t=0;t<=*pos;++t) peak=fmaxf(peak,a[t]);
    for(int t=0;t<=*pos;++t) {
        float p=__expf(a[t]-peak);
        v+=p*kv[t*1024+512+h/8*256+i];
        total+=p;
    }
    y[h*256+i]=v/total*sig(q[h*512+256+i]);
}
__global__ void activate(float* gate,const float* up) {
    int i=blockIdx.x*128+threadIdx.x;
    gate[i]*=sig(gate[i])*up[i];
}
__global__ void shared_add(float* x,const float* y,const float* input,const float* scale,
                           float* host_x,float* host_input) {
    float v=0;
    for(int i=threadIdx.x%32;i<width;i+=32) v+=input[i]*scale[i];
    int j=blockIdx.x*128+threadIdx.x;
    host_x[j]=x[j]+sig(sum(v))*y[j];
    host_input[j]=input[j];
}

struct Exchange {
    float residual[2048], input[2048], logits[256];
    int position;
};
struct Layer {
    Matrix inputs,output,gate_up,down;
    Device<float> norm1,norm2,query,key,bias,rate,filter_w,gain,state,share;
    Device<half> router;
    cudaGraphExec_t graph{};
    ~Layer() { if(graph) cudaGraphExecDestroy(graph); }
    size_t state_count{};
    void init(const Model& model,int i,int cap) {
        std::string p=std::string(root)+"layers."+std::to_string(i)+".";
        auto load=[&](std::string key,size_t n,bool exponent=false) {
            auto values=model[p+key].values();
            if(values.size()!=n) throw std::runtime_error("invalid "+key);
            if(exponent) for(auto& v:values) v=std::exp(v);
            Device<float> data(n);
            check(cudaMemcpy(data.get(),values.data(),n*sizeof(float),cudaMemcpyHostToDevice));
            return data;
        };
        norm1=load("input_layernorm.weight",width);
        norm2=load("post_attention_layernorm.weight",width);
        share=load("mlp.shared_expert_gate.weight",width);
        const auto& r=model[p+"mlp.gate.weight"];
        if(r.type!=1 || r.shape!=std::vector<size_t>{256,width}) throw std::runtime_error("expected FP16 router");
        router=Device<half>(256*width);
        check(cudaMemcpy(router.get(),r.data,r.bytes,cudaMemcpyHostToDevice));
        gate_up.load(model,p+"mlp.shared_expert.",width,{{"gate_proj",512},{"up_proj",512}});
        down.load(model,p+"mlp.shared_expert.",512,{{"down_proj",width}});
        if(i%4==3) {
            p+="self_attn.";
            query=load("q_norm.weight",256);
            key=load("k_norm.weight",256);
            inputs.load(model,p,width,{{"q_proj",8192},{"k_proj",512},{"v_proj",512}});
            output.load(model,p,4096,{{"o_proj",width}});
            state_count=cap*1024;
        } else {
            p+="linear_attn.";
            filter_w=load("conv1d.weight",8192*4);
            bias=load("dt_bias",32);
            rate=load("A_log",32,true);
            gain=load("norm.weight",128);
            inputs.load(model,p,width,{{"in_proj_qkv",8192},{"in_proj_a",32},
                                       {"in_proj_b",32},{"in_proj_z",4096}});
            output.load(model,p,4096,{{"out_proj",width}});
            state_count=4096*128+4*8192;
        }
        state=Device<float>(state_count);
    }
    // Fold transfers into the first and last kernels. Exchange is pinned
    // and CPU access is fenced by stream completion at each router.
    void capture(cudaStream_t s,Exchange* host,Exchange* d,float* scratch,int cap) {
        float *x=d->residual,*u=d->input,*y=scratch+12352,*tmp=y+4096;
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        norm<<<1,256,0,s>>>(x,nullptr,norm1.get(),u,host->residual,&d->position,&host->position);
        inputs.run(u,scratch,s);
        if(query.get()) {
            rotary<<<18,256,0,s>>>(scratch,query.get(),key.get(),state.get(),&d->position);
            scores<<<16,256,0,s>>>(scratch,state.get(),&d->position,tmp,cap);
            attend<<<16,256,0,s>>>(scratch,state.get(),&d->position,tmp,cap,y);
        } else {
            filter<<<64,128,0,s>>>(state.get()+4096*128,filter_w.get(),scratch,&d->position);
            delta<<<1024,128,0,s>>>(state.get(),scratch,scratch+8192,scratch+8224,bias.get(),rate.get(),y);
            gate_delta<<<32,128,0,s>>>(y,scratch+8256,gain.get());
        }
        output.run(y,scratch,s);
        norm<<<1,256,0,s>>>(x,scratch,norm2.get(),u);
        route<<<64,128,0,s>>>(router.get(),u,host->logits);
        gate_up.run(u,scratch,s);
        activate<<<4,128,0,s>>>(scratch,scratch+512);
        down.run(scratch,y,s);
        shared_add<<<16,128,0,s>>>(x,y,u,share.get(),host->residual,host->input);
        cudaGraph_t g{};
        check(cudaStreamEndCapture(s,&g));
        auto result=cudaGraphInstantiate(&graph,g,0);
        cudaGraphDestroy(g);
        check(result);
    }
};
struct Channel {
    Exchange* host{};
    Exchange* mapped{};
    cudaStream_t stream{};
    Channel() {
        check(cudaHostAlloc(&host,sizeof(Exchange),cudaHostAllocMapped));
        *host={};
        auto r=cudaHostGetDevicePointer(&mapped,host,0);
        if(r==cudaSuccess) r=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
        if(r!=cudaSuccess) { cudaFreeHost(host); check(r); }
    }
    ~Channel() { cudaStreamDestroy(stream); cudaFreeHost(host); }
};
} // namespace
struct CudaBackbone::Impl {
    Channel io;
    Device<Exchange> buffer{1};
    Device<float> scratch;
    Layer layers[40];
    Experts experts;
    Vec gain;
    int cap, position=0;
    std::ostream* trace=nullptr;
    double dense_ms=0, moe_ms=0;
    Impl(const Model& m,int n,int prefix,int slots)
        : scratch(16448+std::max(n*16,4096)), experts(m,prefix,slots),
          gain(m[std::string(root)+"norm.weight"].values()),cap(n) {
        if(gain.size()!=width) throw std::runtime_error("invalid final norm");
        for(int i=0;i<40;++i) {
            layers[i].init(m,i,n);
            layers[i].capture(io.stream,io.mapped,buffer.get(),scratch.get(),n);
        }
    }
    void layer(int i) {
        auto& h=*io.host;
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        check(cudaGraphLaunch(layers[i].graph,io.stream));
        check(cudaStreamSynchronize(io.stream));
        int ids[256];
        std::iota(ids,ids+256,0);
        auto p=h.logits;
        for(int j=0;j<256;++j) if(!std::isfinite(p[j])) throw std::runtime_error("invalid router");
        std::partial_sort(ids,ids+8,ids+256,[&](int a,int b){return p[a]==p[b]?a>b:p[a]>p[b];});
        float prob[8],total=0;
        for(int j=0;j<8;++j) total+=(prob[j]=std::exp(p[ids[j]]-p[ids[0]]));
        for(auto& v:prob) v/=total;
        auto split=Clock::now();
        experts.add(i,h.input,ids,prob,h.residual);
        dense_ms+=std::chrono::duration<double,std::milli>(split-start).count();
        moe_ms+=std::chrono::duration<double,std::milli>(Clock::now()-split).count();
        if(trace) {
            *trace<<"route "<<position<<' '<<i;
            for(int j=0;j<8;++j) *trace<<' '<<ids[j]<<' '<<prob[j];
            *trace<<'\n';
        }
    }
};
size_t CudaBackbone::budget(const Model&,size_t n) {
    // 30 delta and 10 full attention layers, Q8 projections, FP16 router,
    // FP32 recurrence and scales, plus graph and scratch headroom.
    return (size_t(1680)<<20)+n*(10*1024+16)*sizeof(float);
}
CudaBackbone::CudaBackbone(const Model& m,size_t n,int cpu,int slots)
    : impl_(std::make_unique<Impl>(m,n,cpu,slots)) { reset(nullptr); }
CudaBackbone::~CudaBackbone()=default;
void CudaBackbone::reset(std::ostream* trace) {
    auto& b=*impl_;
    b.position=0;
    b.trace=trace;
    b.dense_ms=b.moe_ms=0;
    for(auto& l:b.layers)
        check(cudaMemsetAsync(l.state.get(),0,l.state_count*sizeof(float),b.io.stream));
}
Vec CudaBackbone::step(Vec x) {
    auto& b=*impl_;
    if(x.size()!=width || b.position>=b.cap) throw std::invalid_argument("invalid CUDA input");
    auto& h=*b.io.host;
    std::copy(x.begin(),x.end(),h.residual);
    h.position=b.position;
    for(int i=0;i<40;++i) b.layer(i);
    ++b.position;
    float ss=0;
    for(float v:h.residual) ss+=v*v;
    if(!std::isfinite(ss)) throw std::runtime_error("invalid CUDA residual");
    float inv=1/std::sqrt(ss/width+1e-6f);
    for(int i=0;i<width;++i) x[i]=h.residual[i]*inv*(1+b.gain[i]);
    return x;
}
void CudaBackbone::report(std::ostream& o) const {
    auto& b=*impl_;
    o<<"backbone positions="<<b.position<<" dense_ms="<<b.dense_ms<<" experts_ms="<<b.moe_ms<<'\n';
    b.experts.report(o);
}
}
