#include "numeric_trace.hpp"
#include "cuda_backbone.hpp"
#include <utility>
#include "cuda_common.cuh"
#include "cuda_shared.cuh"
#include "ready_batch.hpp"
#include <cstdio>
#include <cstdlib>
#include "cuda_attention.cuh"
#include "experts.hpp"
#include "expert_math.hpp"
#include "decision_trace.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <numeric>
#include <ostream>
#include <initializer_list>
#include <type_traits>

namespace fd3 {
namespace {
using namespace gpu;
constexpr int width = 2048;
constexpr int chunk = Experts::prompt_limit;
constexpr char root[] = "model_weights/model.language_model.";
__device__ float sum(float x) {
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
__device__ float sig(float x) { return 1.f/(1.f+__expf(-x)); }

// Preserve the GGUF Q8_0 block scales, separating them from the signed
// bytes at upload so neighboring lanes can read aligned words.
struct Matrix {
    unsigned char* bytes{};
    int rows, cols;
    // Stack projections sharing the same input in one launch, including
    // the two small delta heads which otherwise occupy only eight CTAs.
    void load(std::span<unsigned char>& arena,const Model& model,const std::string& prefix,int n,
              std::initializer_list<std::pair<const char*,int>> parts) {
        rows=0; cols=n;
        for (auto part:parts) rows+=part.second;
        std::vector<unsigned char> packed(rows*n/32*34);
        int block=0;
        for(auto [key,m]:parts) {
            const auto& t=model[prefix+key+".weight"];
            if (t.type!=8 || t.shape!=std::vector<size_t>{size_t(m),size_t(n)})
                throw std::runtime_error("expected Q8_0 projection "+prefix+key);
            copy_q8(packed.data(),rows*n,block,t.data,m*n/32);
            block+=m*n/32;
        }
        if (packed.size()>arena.size()) throw std::logic_error("CUDA projection bank overflow");
        bytes=arena.data();
        arena=arena.subspan(packed.size());
        check(cudaMemcpy(bytes,packed.data(),packed.size(),cudaMemcpyHostToDevice));
    }
    void run(const float* x,float* out,cudaStream_t stream,int count) const;
};
// The warp reduction and the order of FP32 additions are identical for
// every shape. On prefill each input is shared across Rows outputs, and
// each unpacked Q8 weight across Tile consecutive prompt positions.
template<int Tile, int Rows=1>
__global__ void project(const char4* w,const half* scale,const float4* input,float* out,int n,int count) {
    int row=(blockIdx.x*4+threadIdx.x/32)*Rows;
    int lane=threadIdx.x%32;
    int start=blockIdx.y*Tile;
    float acc[Rows][Tile]={};
    for (int j=lane;j<n;j+=32) {
        char4 a[Rows];
        float d[Rows];
        #pragma unroll
        for(int r=0;r<Rows;++r) {
            int idx=(row+r)*n+j;
            a[r]=w[idx];
            d[r]=__half2float(scale[idx/8]);
        }
        #pragma unroll
        for(int k=0;k<Tile;++k) {
            // Pad the final tile by re-reading its last valid position.
            int token=Tile==1 ? 0 : min(start+k,count-1);
            float4 b=input[token*n+j];
            #pragma unroll
            for(int r=0;r<Rows;++r)
                acc[r][k]+=(a[r].x*b.x+a[r].y*b.y+a[r].z*b.z+a[r].w*b.w)*d[r];
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;++r) {
        #pragma unroll
        for(int k=0;k<Tile;++k) {
            float v=sum(acc[r][k]);
            if (!lane && (Tile==1 || start+k<count)) out[(start+k)*gridDim.x*4*Rows+row+r]=v;
        }
    }
}
void Matrix::run(const float* x,float* out,cudaStream_t stream,int count) const {
    auto w=reinterpret_cast<const char4*>(bytes);
    auto d=reinterpret_cast<const half*>(bytes+rows*cols);
    auto v=reinterpret_cast<const float4*>(x);
    if(count==1) project<1><<<rows/4,128,0,stream>>>(w,d,v,out,cols/4,count);
    else if(count==2) project<2><<<rows/4,128,0,stream>>>(w,d,v,out,cols/4,count);
    else if(count<=4) project<4><<<rows/4,128,0,stream>>>(w,d,v,out,cols/4,count);
    else project<8,4><<<dim3(rows/16,(count+7)/8),128,0,stream>>>(w,d,v,out,cols/4,count);
}
// Native GGUF Q8_0 blocks, one scale per warp. Do not round the
// dequantized router weights back to half before the dot product.
struct RouterBlock {
    half scale;
    signed char values[32];
};
static_assert(sizeof(RouterBlock)==34);
template<class T,bool decode=false>
__global__ void route(const T* weights,const float* x,float* scores,float* publish,float* device,
                      const float* shared,float* gate,
                      const unsigned char* gate_up=nullptr,float* activation=nullptr) {
    int row=blockIdx.x*4+threadIdx.x/32;
    x+=blockIdx.y*width;
    if constexpr (decode) {
        if (blockIdx.x>=65) {
            int col=row-65*4;
            float v=gpu::shared_row<2048,1024,true>(gate_up,x,col);
            if (threadIdx.x%32==0) activation[col]=v;
            return;
        }
    }
    // The optional last block produces one shared gate per row. Keep it
    // outside the 256 routed scores and use the original warp reduction.
    if (blockIdx.x==64) {
        if (threadIdx.x<32) {
            float v=0;
            for (int j=threadIdx.x;j<width;j+=32) v+=x[j]*shared[j];
            float score=sum(v);
            if (!threadIdx.x) gate[blockIdx.y]=sig(score);
        }
        return;
    }
    scores+=blockIdx.y*256;
    int j=blockIdx.x*128+threadIdx.x;
    if (publish && j<width) publish[j]=x[j];
    float v=0;
    for(int j=threadIdx.x%32;j<width;j+=32) {
        int i=row*width+j;
        if constexpr(std::is_same_v<T,half>) {
            v+=__half2float(weights[i])*x[j];
        } else {
            const auto& block=weights[i/32];
            v+=(__half2float(block.scale)*float(block.values[i%32]))*x[j];
        }
    }
    v=sum(v);
    if(threadIdx.x%32==0) {
        scores[row]=v;
        if(device) device[row]=v;
    }
}
// Carry the dispatch decision together with the position through the
// first normalization. No mapped host load in the routing warp.
struct alignas(16) LayerHeader {
    int position;
    Dispatch plan;
    int reserved;
};
__global__ void norm(float* x,const float* add,const float* scale,float* out,
                     const float* source=nullptr,LayerHeader* pos=nullptr,const LayerHeader* time=nullptr) {
    __shared__ float s[8];
    int lane=threadIdx.x;
    const int offset=blockIdx.x*width;
    x+=offset;
    out+=offset;
    if(source) source+=offset;
    if(add) add+=offset;
    if(source && !lane && !blockIdx.x) *pos=*time;
    // One block owns the entire row. Fetch the gain with the residual
    // and keep all eight lane values live through the RMS reduction.
    float v=0, values[width/256], gain[width/256];
    #pragma unroll
    for (int j=0;j<width/256;++j) {
        int i=lane+j*256;
        float a=source ? source[i] : x[i];
        if (add) a+=add[i];
        if (source || add) x[i]=a;
        values[j]=a;
        gain[j]=1+scale[i];
        v+=a*a;
    }
    v=sum(v);
    if(lane%32==0) s[lane/32]=v;
    __syncthreads();
    v=rsqrtf(sum(lane%32<8?s[lane%32]:0.f)/width+1.e-6f);
    #pragma unroll
    for (int j=0;j<width/256;++j) out[lane+j*256]=values[j]*v*gain[j];
}
constexpr int history_rows=4;
// Recurrence stays serial in time. One CTA owns a whole normalized
// head and never reads a neighbor's history, including at ring wrap.
__global__ void filter(float* history,const float* coeff,float* qkv,const LayerHeader* header,int count,const float* bias,const float* rate,
                       const DecodeRow* batch=nullptr,unsigned long long offset=0) {
    int position;
    if (batch) {
        auto row=batch[blockIdx.y];
        position=row.position;
        history=row.history+offset+4096*128;
        qkv+=blockIdx.y*12352;
    } else position=header->position;
    int i=blockIdx.x*128+threadIdx.x;
    __shared__ float tmp[4];
    for(int k=0;k<count;++k,qkv+=12352) {
        // Each head shares decay and beta across all 128 rows.
        if (i<32) {
            float t=qkv[8192+i]+bias[i];
            qkv[8192+i]=expf(-rate[i]*(fmaxf(t,0)+log1pf(expf(-fabsf(t)))));
            qkv[8224+i]=sig(qkv[8224+i]);
        }
        int t=position+k;
        history[(t%history_rows)*8192+i]=qkv[i];
        int prior=t;
        float x=0;
        for(int j=0;j<4;++j) {
            int row=j ? prior-j : t;
            x+=history[((row+history_rows)%history_rows)*8192+i]*coeff[i*4+3-j];
        }
        x*=sig(x);
        if(i<4096) {
            float s=sum(x*x);
            if(threadIdx.x%32==0) tmp[threadIdx.x/32]=s;
            __syncthreads();
            x*=rsqrtf(sum(threadIdx.x%32<4?tmp[threadIdx.x%32]:0.f)+1.e-6f);
            if(count>1) __syncthreads();
        }
        qkv[i]=x;
    }
}
__global__ void delta(float* state,const float* qkv,float* y,int count,
                      const DecodeRow* batch=nullptr,unsigned long long offset=0) {
    if (batch) {
        state=batch[blockIdx.y].history+offset;
        qkv+=blockIdx.y*12352;
        y+=blockIdx.y*4096;
    }
    int row=blockIdx.x*4+threadIdx.x/32, h=row/128, lane=threadIdx.x%32;
    int base=(h/2)*128;
    auto s=reinterpret_cast<float4*>(state+row*128);
    float4 v=s[lane];
    for(int step=0;step<count;++step,qkv+=12352,y+=4096) {
        float decay=qkv[8192+h];
        float4 k=reinterpret_cast<const float4*>(qkv+base+2048)[lane];
        float4 q=reinterpret_cast<const float4*>(qkv+base)[lane];
        float d=qkv[8224+h]*(qkv[4096+row]-decay*sum(v.x*k.x+v.y*k.y+v.z*k.z+v.w*k.w));
        v={v.x*decay+d*k.x,v.y*decay+d*k.y,v.z*decay+d*k.z,v.w*decay+d*k.w};
        float z=sum(v.x*q.x+v.y*q.y+v.z*q.z+v.w*q.w);
        if(!lane) y[row]=z*rsqrtf(128.f);
    }
    s[lane]=v;
}
__global__ void gate_delta(float* y,const float* z,const float* gain) {
    int i=blockIdx.x*128+threadIdx.x;
    __shared__ float tmp[4];
    y+=blockIdx.y*4096;
    z+=blockIdx.y*12352;
    float x=y[i], s=sum(x*x);
    if(i%32==0) tmp[threadIdx.x/32]=s;
    __syncthreads();
    y[i]=x*rsqrtf(sum(i%32<4?tmp[i%32]:0.f)/128+1.e-6f)*gain[threadIdx.x]*z[i]*sig(z[i]);
}
__global__ void rotary(float* qkv,const float* qs,const float* ks,float* kv,const LayerHeader* header,
                       const DecodeRow* batch=nullptr,unsigned long long offset=0) {
    int h=blockIdx.x, i=threadIdx.x, t=batch ? batch[blockIdx.y].position : header->position+blockIdx.y;
    if (batch) kv=batch[blockIdx.y].history+offset;
    int logical=t;
    qkv+=blockIdx.y*9216;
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
        float angle=float(logical)/powf(1.e7f,float(i%32)/32);
        v=v*cosf(angle)+(i<32?-1:1)*normed[i^32]*sinf(angle);
    }
    if(h<16) head[i]=v;
    else {
        int j=(h-16)*256+i;
        kv[t*1024+j]=v;
        kv[t*1024+512+j]=qkv[8704+j];
    }
}
__global__ void activate(float* gate,float* activated) {
    gate+=blockIdx.y*1024;
    activated+=blockIdx.y*512;
    int i=blockIdx.x*128+threadIdx.x;
    activated[i]=gate[i]*(sig(gate[i])*gate[i+512]);
}
__global__ void shared_add(float* x,const float* y,const float* input,const float* scale,
                           float* host_x,float* host_input) {
    int offset=blockIdx.y*width;
    x+=offset;
    y+=offset;
    input+=offset;
    host_x+=offset;

    float v=0;
    for(int i=threadIdx.x%32;i<width;i+=32) v+=input[i]*scale[i];
    int j=blockIdx.x*128+threadIdx.x;
    host_x[j]=x[j]+sig(sum(v))*y[j];
    if (host_input) host_input[offset+j]=input[j];
}

constexpr int max_group=8;
struct Participant {
    DecodeRow row;
    float* mapped;
};
struct Exchange {
    float residual[chunk*width], input[chunk*width], logits[chunk*256];
    float gate[chunk];
    LayerHeader header;
    Participant group[max_group];
};
struct History {
    float* state{};
    Graph graph;
};
struct Layer {
    Matrix inputs,output,gate_up,down;
    Device<float> norm1,norm2,query,key,bias,rate,filter_w,gain,share;
    Device<unsigned char> router;
    bool q8_router{};
    size_t state_count{};
    void init(const Model& model,int i,int cap,std::span<unsigned char>& arena) {
        std::string p=std::string(root)+"layers."+std::to_string(i)+".";
        auto load=[&](std::string key,size_t n,bool exponent=false) {
            auto values=model[p+key].values();
            if(values.size()!=n) throw std::runtime_error("invalid "+key);
            if(exponent) for(auto& v:values) v=rounded_exp(v);
            Device<float> data(n);
            check(cudaMemcpy(data.get(),values.data(),n*sizeof(float),cudaMemcpyHostToDevice));
            return data;
        };
        norm1=load("input_layernorm.weight",width);
        norm2=load("post_attention_layernorm.weight",width);
        share=load("mlp.shared_expert_gate.weight",width);
        const auto& r=model[p+"mlp.gate.weight"];
        if((r.type!=1 && r.type!=8) || r.shape!=std::vector<size_t>{256,width})
            throw std::runtime_error("expected FP16 or Q8_0 router at "+p+"mlp.gate.weight");
        q8_router=r.type==8;
        router=Device<unsigned char>(r.bytes);
        check(cudaMemcpy(router.get(),r.data,r.bytes,cudaMemcpyHostToDevice));
        gate_up.load(arena,model,p+"mlp.shared_expert.",width,{{"gate_proj",512},{"up_proj",512}});
        down.load(arena,model,p+"mlp.shared_expert.",512,{{"down_proj",width}});
        if(i%4==3) {
            p+="self_attn.";
            query=load("q_norm.weight",256);
            key=load("k_norm.weight",256);
            inputs.load(arena,model,p,width,{{"q_proj",8192},{"k_proj",512},{"v_proj",512}});
            output.load(arena,model,p,4096,{{"o_proj",width}});
            state_count=cap*1024;
        } else {
            p+="linear_attn.";
            filter_w=load("conv1d.weight",8192*4);
            bias=load("dt_bias",32);
            rate=load("A_log",32,true);
            gain=load("norm.weight",128);
            inputs.load(arena,model,p,width,{{"in_proj_qkv",8192},{"in_proj_a",32},
                                       {"in_proj_b",32},{"in_proj_z",4096}});
            output.load(arena,model,p,4096,{{"out_proj",width}});
            state_count=4096*128+history_rows*8192;
        }
    }
    // Fold transfers into the first and last kernels. Exchange is pinned
    // and CPU access is fenced by stream completion at each router.
    Experts::SharedOutput forward(float* state,cudaStream_t s,Exchange* host,Exchange* d,float* scratch,int cap,int count,
                 cudaEvent_t ready=nullptr,bool resident=false,
                 const DecodeRow* batch=nullptr,size_t offset=0,bool decode=false) const {
        float *x=d->residual,*u=d->input,*y=scratch+12352*count,*tmp=y+4096*count;
        norm<<<count,256,0,s>>>(x,nullptr,norm1.get(),u,host==d ? nullptr : host->residual,
                                  &d->header,&host->header);
        inputs.run(u,scratch,s,count);
        if(query.get()) {
            rotary<<<dim3(18,count),256,0,s>>>(scratch,query.get(),key.get(),state,&d->header,batch,offset);
            gpu::AttentionRows rows{scratch,state,tmp,y,batch ? nullptr : &d->header.position,0,cap,9216,4096,batch,offset};
            gpu::attention<false>(rows,count,s);
        } else {
            dim3 grid(64,batch ? count : 1);
            int steps=batch ? 1 : count;
            filter<<<grid,128,0,s>>>(batch ? nullptr : state+4096*128,filter_w.get(),scratch,
                                     &d->header,steps,bias.get(),rate.get(),batch,offset);
            grid.x=1024;
            delta<<<grid,128,0,s>>>(state,scratch,y,steps,batch,offset);
            gate_delta<<<dim3(32,count),128,0,s>>>(y,scratch+8256,gain.get());
        }
        output.run(y,scratch,s,count);
        norm<<<count,256,0,s>>>(x,scratch,norm2.get(),u);
        auto dispatch=[&](auto weights) {
            if (decode) {
                using T=std::remove_cv_t<std::remove_pointer_t<decltype(weights)>>;
                route<T,true><<<65+128,128,0,s>>>(weights,u,d->logits,nullptr,nullptr,
                                                   share.get(),d->gate,gate_up.bytes,scratch);
                return;
            }
            route<<<dim3(resident ? 65 : 64,count),128,0,s>>>(
                weights,u,resident ? d->logits : host->logits,ready?host->input:nullptr,
                ready?d->logits:nullptr,share.get(),d->gate);
        };
        if(q8_router) dispatch(reinterpret_cast<const RouterBlock*>(router.get()));
        else dispatch(reinterpret_cast<const half*>(router.get()));
        if (decode) return {d->gate,y};
        if(ready) check(cudaEventRecordWithFlags(ready,s,cudaEventRecordExternal));
        gate_up.run(u,scratch,s,count);
        activate<<<dim3(4,count),128,0,s>>>(scratch,tmp);
        down.run(tmp,y,s,count);
        if (resident) return {d->gate,y};
        shared_add<<<dim3(16,count),128,0,s>>>(x,y,u,share.get(),host->residual,ready ? nullptr : host->input);
        return {};
    }
    void capture(History& h,cudaStream_t s,Exchange* host,Exchange* d,float* scratch,
                 int cap,cudaEvent_t ready,Experts& experts,int layer,const Matrix* next,int limit) const {
        h.graph.capture(s,[&] {
            forward(h.state,s,host,d,scratch,cap,1,ready);
            if(ready) experts.capture(layer,d->logits,d->input,&d->header.plan,s,next ? next->bytes : nullptr,
                                      next ? std::min(limit,next->cols*next->rows) : 0);
        });
    }
};
// Device allocations round up independently. Pack all Q8 matrices into
// one immutable bank. Each matrix begins on a multiple of 256 bytes.
struct LayerBank {
    static constexpr size_t q8_bytes =
        size_t(width)*(40*(3*512+4096)+30*12352+10*9216)/32*34;
    Device<unsigned char> storage{q8_bytes};
    std::array<Layer,40> layers;

    LayerBank(const Model& model,int cap) {
        std::span<unsigned char> arena{storage.get(),q8_bytes};
        for(int i=0;i<40;++i) layers[i].init(model,i,cap,arena);
        if (!arena.empty()) throw std::logic_error("incomplete CUDA projection bank");
    }
};

struct Channel {
    Exchange* host{};
    Exchange* mapped{};
    cudaStream_t stream{};
    cudaEvent_t ready{};
    explicit Channel(bool hot) {
        check(cudaHostAlloc(&host,2*sizeof(Exchange),cudaHostAllocMapped));
        host[0].header=host[1].header={};
        auto r=cudaHostGetDevicePointer(&mapped,host,0);
        // Keep the serial layer chain ahead of asynchronous DAC and C2..C9.
        int priority=0;
        if(r==cudaSuccess && hot) r=cudaDeviceGetStreamPriorityRange(nullptr,&priority);
        if(r==cudaSuccess) r=cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,priority);
        if(r==cudaSuccess && hot)
            r=cudaEventCreateWithFlags(&ready,cudaEventDisableTiming);
        if(r!=cudaSuccess) {
            if(stream) cudaStreamDestroy(stream);
            cudaFreeHost(host);
            check(r);
        }
    }
    ~Channel() {
        if(ready) cudaEventDestroy(ready);
        cudaStreamDestroy(stream);
        cudaFreeHost(host);
    }
};

// The graph never captures another session's addresses. Only these descriptors
// change between replays, including when a shorter request leaves the group.
__global__ void gather_rows(const Participant* src,DecodeRow* rows,float* x) {
    int k=blockIdx.x;
    if (!threadIdx.x) rows[k]=src[k].row;
    for (int j=threadIdx.x;j<width;j+=256) x[k*width+j]=src[k].mapped[j];
}
__global__ void scatter_rows(const float* x,const Participant* dst) {
    int k=blockIdx.x;
    for (int j=threadIdx.x;j<width;j+=256) dst[k].mapped[j]=x[k*width+j];
}

struct GroupGraph {
    Channel io{true};
    Device<Exchange> buffer{1};
    Device<DecodeRow> rows{max_group};
    Device<int> table{40*256};
    Device<float> scratch;
    Experts::ResidentBank weights;
    const bool paired=[] {
        auto v=std::getenv("FD3_PAIR_EXPERTS");
        return v && v[0]=='1' && !v[1];
    }();
    Device<unsigned> stats;
    Graph graphs[max_group+1];
    bool built[max_group+1]{};

    GroupGraph(int cap,Experts& experts)
        : scratch(max_group*(16448+std::max(cap*16,512)+8*Experts::group_words)),
          weights(experts.resident_bank(table.get(),io.stream)) {
#ifdef FD3_BATCH_BENCH
        if (paired) {
            stats=Device<unsigned>(1);
            check(cudaMemsetAsync(stats.get(),0,sizeof(unsigned),io.stream));
            check(cudaStreamSynchronize(io.stream));
        }
#endif
    }
#ifdef FD3_BATCH_BENCH
    ~GroupGraph() {
        unsigned n;
        if (stats.get() && cudaMemcpy(&n,stats.get(),sizeof(n),cudaMemcpyDeviceToHost)==cudaSuccess)
            std::fprintf(stderr,"paired rows=%u\n",n);
    }
#endif

    void run(std::span<Participant> group,LayerBank& bank,int cap) {
        int n=int(group.size());
        std::copy(group.begin(),group.end(),io.host->group);
        auto stream=io.stream;
        if (!built[n]) {
            graphs[n].capture(stream,[&] {
                auto* d=buffer.get();
                auto* work=scratch.get()+n*(16448+std::max(cap*16,512));
                gather_rows<<<n,256,0,stream>>>(io.mapped->group,rows.get(),d->residual);
                size_t offset=0;
                for (int i=0;i<40;++i) {
                    auto& layer=bank.layers[i];
                    auto shared=layer.forward(nullptr,stream,d,d,scratch.get(),cap,n,nullptr,true,rows.get(),offset);
                    Experts::capture_group(weights,table.get()+i*256,n,d->logits,d->input,
                                           d->residual,work,stream,paired,stats.get(),shared);
                    offset+=layer.state_count;
                }
                scatter_rows<<<n,256,0,stream>>>(d->residual,io.mapped->group);
            });
            built[n]=true;
        }
        graphs[n].launch(stream);
        check(cudaStreamSynchronize(stream));
    }
};

int decode_limit() {
    auto v=std::getenv("FD3_DECODE_BATCH");
    return v && v[0]>='2' && v[0]<='8' && !v[1] ? v[0]-'0' : 1;
}
struct Scheduler {
    ReadyBatch<Participant,max_group> queue;
    std::unique_ptr<GroupGraph> graph;
    const int limit=decode_limit();
    std::atomic<unsigned> decoders{0};
#ifdef FD3_BATCH_BENCH
    unsigned calls[max_group+1]{};
    std::atomic<unsigned> bypassed{0};
    ~Scheduler() {
        std::fprintf(stderr,"decode bypass=%u\n",bypassed.load());
        for (int n=1;n<=max_group;++n) if (calls[n])
            std::fprintf(stderr,"decode width=%d launches=%u\n",n,calls[n]);
    }
#endif
};
} // namespace
struct CudaBackbone::Impl {
    std::shared_ptr<Scheduler> scheduler=std::make_shared<Scheduler>();
    Channel io;
    Device<Exchange> buffer{2};
    Device<float> scratch;
    std::shared_ptr<LayerBank> bank;
    Device<float> history_storage;
    size_t history_size=0;
    Experts experts;
    std::shared_ptr<std::atomic<unsigned>> active=std::make_shared<std::atomic<unsigned>>(0);
    unsigned participants=0;
    bool wide=false;
    void rebalance(bool prefill=false) {
        unsigned now=active->load(std::memory_order_relaxed);
        if (now==participants && wide==prefill) return;
        experts.resize_team(now,prefill);
        participants=now;
        wide=prefill;
    }
    History history[40];
    struct Segment { Graph graph; int end=0; };
    Segment segments[40];
    bool segmented=false;
    // The upload may finish during calibration. Capture only after freeze
    // fixes the table and offsets, never infer residency from a route hit.
    void prepare_segments() {
        if (segmented || !experts.frozen()) return;
        for (int i=0;i<40;) {
            if (!experts.resident(i)) { ++i; continue; }
            int end=i+1;
            while (end<40 && experts.resident(end)) ++end;
            auto* d=buffer.get();
            segments[i].graph.capture(io.stream,[&] {
                for (int j=i;j<end;++j) {
                    auto shared=bank->layers[j].forward(history[j].state,io.stream,j==i ? io.mapped : d,
                                            d,scratch.get(),cap,1,nullptr,true,nullptr,0,true);
                    experts.capture_resident(j,d->logits,d->input,d->residual,
                                             j+1==end ? io.mapped->residual : d->residual,io.stream,shared,
                                             bank->layers[j].down.bytes,scratch.get());
                }
            });
            segments[i].end=end;
            i=end;
        }
        segmented=true;
    }
    Vec gain;
    int cap, position=0, lookahead=0, reclaim=0;
    std::ostream* trace=nullptr;
    double dense_ms=0, moe_ms=0;
    struct Phase {
        uint64_t rows=0;
        double router_ready_ms=0, top8_ms=0, moe_ms=0;
        Experts::Timing times;
    };
    struct Profile { Phase prefill[40], decode[40]; } profile;
    Impl(const Model& m,int n,int prefix,int slots,bool adaptive,bool prefetch,uint32_t flags)
        : io(prefix==40 && (slots>0 || prefetch)), scratch(chunk*(16448+std::max(n*16,512))),
          bank(std::make_shared<LayerBank>(m,n)), experts(m,prefix,slots,adaptive,flags),
          gain(m[std::string(root)+"norm.weight"].values()),cap(n) {
        if(gain.size()!=width) throw std::runtime_error("invalid final norm");
        if (prefetch) {
            int device=0, l2=0;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,device));
            // Leave space for current-frame activations and asynchronous audio.
            lookahead=3*(l2/4);
        }
        capture();
    }
    Impl(Impl& src, ShareWeights tag)
        : scheduler(src.scheduler),io(src.io.ready!=nullptr), scratch(chunk*(16448+std::max(src.cap*16,512))),
          bank(src.bank),
          experts(src.experts,tag), active(src.active), gain(src.gain), cap(src.cap), lookahead(src.lookahead) {
        capture();
    }
    void capture() {
        size_t floats=0;
        for (const auto& layer : bank->layers) floats+=layer.state_count;
        history_size=floats;
        history_storage=Device<float>(floats);
        auto* cursor=history_storage.get();
        for(int i=0;i<40;++i) {
            history[i].state=cursor;
            cursor+=bank->layers[i].state_count;
            const Matrix* next=i<39 ? &bank->layers[i+1].inputs : nullptr;
            bank->layers[i].capture(history[i],io.stream,io.mapped,buffer.get(),scratch.get(),
                                 cap,io.ready,experts,i,next,lookahead);
        }
    }
    static void route_top8(const float* p,int* selected,float* prob) {
        int ids[256];
        std::iota(ids,ids+256,0);
        for(int j=0;j<256;++j) if(!std::isfinite(p[j])) throw std::runtime_error("invalid router");
        std::partial_sort(ids,ids+8,ids+256,[&](int a,int b){return p[a]==p[b]?a>b:p[a]>p[b];});
        std::copy_n(ids,8,selected);
        float total=0;
        // A host libm ULP here propagates into the next recurrent update.
        for(int j=0;j<8;++j) total+=(prob[j]=rounded_exp(p[ids[j]]-p[ids[0]]));
        for(int j=0;j<8;++j) prob[j]/=total;
    }
    void clear_history(int i) {
        if (!bank->layers[i].query.get())
            check(cudaMemsetAsync(history[i].state,0,bank->layers[i].state_count*sizeof(float),io.stream));
    }
    struct Tile { int index, rows; };
    void submit(int i,Tile tile) {
        if (!io.host[tile.index].header.position) clear_history(i);
        bank->layers[i].forward(history[i].state,io.stream,io.mapped+tile.index,buffer.get()+tile.index,
                                scratch.get(),cap,tile.rows);
    }
    // Only the expert projections are independent across prompt rows. Keep
    // each tile's causal GDN/KV updates on the original dense stream.
    void resident_tiles(int first,int second) try {
        for (int i=0;i<40;++i) {
            if (!position) clear_history(i);
            for (int slot=0;slot<(second ? 2 : 1);++slot) {
                int count=slot ? second : first;
                auto* d=buffer.get()+slot;
                auto shared=bank->layers[i].forward(history[i].state,io.stream,i ? d : io.mapped+slot,
                                        d,scratch.get(),cap,count,nullptr,true);
                experts.resident_prompt(i,count,d->logits,d->input,d->residual,io.stream,shared);
            }
        }
        for (int slot=0;slot<(second ? 2 : 1);++slot)
            check(cudaMemcpyAsync(io.host[slot].residual,buffer.get()[slot].residual,
                                  (slot ? second : first)*width*sizeof(float),
                                  cudaMemcpyDeviceToHost,io.stream));
        check(cudaStreamSynchronize(io.stream));
    } catch (...) {
        cudaStreamSynchronize(io.stream);
        throw;
    }
    // For paired prompt tiles the first submission starts the pipeline.
    // All later dense work is queued by its predecessor on the same stream.
    void layer(int i,int count=1,bool use_hot=false,int slot=-1,int other_rows=0) try {
        bool prompt=slot>=0;
        auto& h=io.host[prompt ? slot : 0];
        using Clock=std::chrono::steady_clock;
        auto start=trace ? Clock::now() : Clock::time_point{};
        if (prompt) {
            if (!other_rows || (!i && !slot)) submit(i,{slot,count});
        } else {
            if (!position) clear_history(i);
            {
                experts.plan(position,trace,h.header.plan);
                history[i].graph.launch(io.stream);
            }
        }
        // An external graph event exposes logits while the shared expert
        // still runs. Logits and the normalized input precede the residual.
        bool early=!prompt && io.ready;
        if(early) {
            check(cudaEventSynchronize(io.ready));
        } else check(cudaStreamSynchronize(io.stream));
        // A(i) frees the stream for B(i), then B(i) for A(i+1).
        // Charge submission and uncovered waiting to dense time, not top-8.
        if (other_rows && i+slot<40) submit(i+slot,{1-slot,other_rows});
        auto routed=trace ? Clock::now() : Clock::time_point{};
        int ids[chunk*8];
        float prob[chunk*8];
        for(int k=0;k<count;++k) {
            route_top8(h.logits+k*256,ids+k*8,prob+k*8);
        }
        auto split=trace ? Clock::now() : Clock::time_point{};
        auto& stat=prompt ? profile.prefill[i] : profile.decode[i];
        auto timing=trace ? &stat.times : nullptr;
        if(!prompt) experts.add(i,h.input,ids,prob,h.residual,early?io.stream:nullptr,timing);
        else experts.batch(i,count,h.input,ids,prob,h.residual,use_hot?buffer.get()[slot].input:nullptr,timing);
        if (trace) {
            using Ms=std::chrono::duration<double,std::milli>;
            double expert=Ms(Clock::now()-split).count();
            dense_ms+=Ms(split-start).count();
            moe_ms+=expert;
            stat.rows+=count;
            stat.router_ready_ms+=Ms(routed-start).count();
            stat.top8_ms+=Ms(split-routed).count();
            stat.moe_ms+=expert;
        }
        if(trace) for(int k=0;k<count;++k) {
#ifdef FD3_NUMERIC_TRACE
            numeric_row(*trace, "bb", h.header.position+k, i, {h.residual+k*width, width});
            numeric_row(*trace, "router", h.header.position+k, i, {h.logits+k*256, 256});
#endif
            *trace<<"layer_bits "<<h.header.position+k<<' '<<i<<' '
                  <<signature({h.input+k*width,width})<<' '
                  <<signature({h.residual+k*width,width})<<'\n';
            *trace<<"route "<<h.header.position+k<<' '<<i;
            for(int j=0;j<8;++j) *trace<<' '<<ids[k*8+j]<<' '<<prob[k*8+j];
            *trace<<'\n';
        }
    } catch (...) {
        // A decode graph or the next prompt tile may still own the exchange.
        cudaStreamSynchronize(io.stream);
        throw;
    }
    Vec finish(const float* residual) const {
        float ss=0;
        for(int i=0;i<width;++i) ss+=residual[i]*residual[i];
        if(!std::isfinite(ss)) throw std::runtime_error("invalid CUDA residual");
        float inv=1/std::sqrt(ss/width+1e-6f);
        Vec x(width);
        for(int i=0;i<width;++i) x[i]=residual[i]*inv*(1+gain[i]);
        return x;
    }
    // Save the recurrent matrices and four-tap history in full. Attention
    // reads only its causal prefix, so stale KV entries beyond it never matter.
    size_t prefix_floats(size_t n) const {
        if (!n || n>size_t(cap)) throw std::logic_error("invalid Backbone prefix length");
        size_t total=0;
        for (const auto& l:bank->layers) total+=l.query.get()?n*1024:l.state_count;
        return total;
    }
    template<class T> void transfer(size_t n, std::span<T> host) {
        constexpr bool save=!std::is_const_v<T>;
        if (host.size()!=prefix_floats(n) || size_t(position)!=(save?n:0))
            throw std::logic_error("invalid Backbone prefix state");
        if (!save) experts.freeze_hot();
        cudaError_t status=cudaSuccess;
        for (int i=0;i<40 && status==cudaSuccess;++i) {
            const auto& l=bank->layers[i];
            const auto count=l.query.get()?n*1024:l.state_count;
            auto* state=history[i].state;
            if constexpr (save)
                status=cudaMemcpyAsync(host.data(),state,count*sizeof(float),cudaMemcpyDeviceToHost,io.stream);
            else
                status=cudaMemcpyAsync(state,host.data(),count*sizeof(float),cudaMemcpyHostToDevice,io.stream);
            host=host.subspan(count);
        }
        // Drain earlier transfers even when a later enqueue fails.
        check(cudaStreamSynchronize(io.stream));
        check(status);
        if (!save) position=int(n);
    }
};
size_t CudaBackbone::budget(const Model&,size_t n) {
    // 30 delta and 10 full attention layers, Q8 projections, FP16 router upper bound,
    // FP32 recurrence and scales, plus graph and scratch headroom.
    // Only the live KV cache is device-resident.
    constexpr size_t router = 40*256*width*sizeof(half);
    constexpr size_t recurrent = 30*(4096*128+history_rows*8192);
    const size_t scratch = chunk*(16448+std::max<size_t>(n*16,512));
    // One extra graph workspace per shared model, including executable headroom.
    const size_t group=decode_limit()>1 ? sizeof(Exchange)+(16u<<20)+
        max_group*(scratch/chunk+8*Experts::group_words)*sizeof(float) : 0;
    return group + LayerBank::q8_bytes + router + (24u<<20) + 2*sizeof(Exchange)
           + sizeof(float)*(recurrent+n*10*1024+scratch);
}
CudaBackbone::CudaBackbone(const Model& m,size_t n,int cpu,int slots,bool adaptive,bool prefetch,uint32_t flags)
    : impl_(std::make_unique<Impl>(m,n,cpu,slots,adaptive,prefetch,flags)) {}
void CudaBackbone::dac_active(bool active) { impl_->experts.dac_active(active); }
CudaBackbone::CudaBackbone(CudaBackbone& source, ShareWeights tag)
    : impl_(std::make_unique<Impl>(*source.impl_,tag)) {}
CudaBackbone::~CudaBackbone()=default;
std::span<float> CudaBackbone::idle_history() {
    // Called under the handle's exclusive operation guard, between requests.
    // begin() restarts at row zero. Each layer either restores its prefix,
    // clears recurrent state or overwrites attention rows before reading.
    auto& b=*impl_;
    check(cudaStreamSynchronize(b.io.stream));
    return {b.history_storage.get(),b.history_size};
}
bool CudaBackbone::uses_ssd() const { return impl_->experts.uses_ssd(); }
double CudaBackbone::tune(unsigned op,const uint32_t* config) {
    return impl_->experts.tune(op,config);
}
void CudaBackbone::rank_experts(std::span<const uint32_t> counts) {
    impl_->experts.rank_experts(counts);
}
CudaBackbone::Activity CudaBackbone::begin(std::ostream* trace) {
    auto& b=*impl_;
    b.experts.freeze_hot();
    b.position=0;
    b.trace=trace;
    b.dense_ms=b.moe_ms=0;
    b.profile={};
    return Activity(*b.active);
}
std::atomic<unsigned>& CudaBackbone::decoder_count() { return impl_->scheduler->decoders; }
void CudaBackbone::lease(const std::array<float*,13>& tower) {
    auto& b=*impl_;
    KvLease::Pages pages{};
    std::copy(tower.begin(),tower.end(),pages.begin());
    size_t j=tower.size();
    for (int i=0;i<40;++i) {
        auto& layer=b.bank->layers[i];
        if (!layer.query.get()) continue;
        if (j==pages.size() || layer.state_count!=size_t(b.cap)*KvLease::width)
            throw std::logic_error("unexpected attention cache layout");
        pages[j++]=b.history[i].state;
    }
    if (j!=pages.size()) throw std::logic_error("unexpected attention layer count");
    b.reclaim=b.experts.borrow(pages,b.cap,b.position,b.trace);
}
Vec CudaBackbone::step(Vec x) {
    auto& b=*impl_;
    constexpr int first=0;
    if (!first) b.rebalance();
    if(x.size()!=width || b.position>=b.cap) throw std::invalid_argument("invalid CUDA input");
    if (b.reclaim && b.position>=b.reclaim)
        b.reclaim=b.experts.release(b.position,b.trace);
    auto& h=*b.io.host;
    if (!first) std::copy(x.begin(),x.end(),h.residual);
    h.header.position=b.position;
    bool direct=!first && b.position && !b.trace;
    if (direct && !b.segmented) b.prepare_segments();
    auto& scheduler=*b.scheduler;
    // One executor plus two waiting rows is the smallest useful queue.
    // Independent graphs own per-lane scratch, so a departing group need
    // not drain before the next frame takes the low-load path.
    const bool eligible=direct && scheduler.limit>1 && b.segments[0].end==40;
    const bool batch=eligible && scheduler.decoders.load(std::memory_order_relaxed)>2;
#ifdef FD3_BATCH_BENCH
    if (eligible && !batch) ++scheduler.bypassed;
#endif
    if (batch) {
        scheduler.queue.submit({{b.history_storage.get(),b.position},b.io.mapped->residual},
                               scheduler.limit,[&](std::span<Participant> group) {
#ifdef FD3_BATCH_BENCH
            ++scheduler.calls[group.size()];
#endif
            if (group.size()==1) {
                b.segments[0].graph.launch(b.io.stream);
                check(cudaStreamSynchronize(b.io.stream));
            } else {
                if (!scheduler.graph) scheduler.graph=std::make_unique<GroupGraph>(b.cap,b.experts);
                scheduler.graph->run(group,*b.bank,b.cap);
            }
        });
        ++b.position;
        return b.finish(h.residual);
    }
    for (int i=first;i<40;) {
        if (direct && b.segments[i].end) {
            b.segments[i].graph.launch(b.io.stream);
            check(cudaStreamSynchronize(b.io.stream));
            i=b.segments[i].end;
        } else b.layer(i++);
    }
    ++b.position;
    return b.finish(h.residual);
}
size_t CudaBackbone::prefix_floats(size_t n) const { return impl_->prefix_floats(n); }
void CudaBackbone::save_prefix(std::span<float> dest) { impl_->transfer(impl_->position,dest); }
void CudaBackbone::restore_prefix(size_t n, std::span<const float> src) { impl_->transfer(n,src); }
std::vector<Vec> CudaBackbone::prefill(std::span<const Vec> inputs,bool use_hot) {
    auto& b=*impl_;
    // Avoid changing the worker count again for the short target that
    // immediately follows a fresh reference. Decode calls rebalance().
    b.rebalance((inputs.size()>=32 || b.wide) && b.experts.wide_prefill());
    const int panel=b.wide ? chunk : 32;
    // The envelope has no target frames to calibrate on. Once frozen,
    // run it through the same rank-ordered CPU/GPU tiles as text prefill.
    use_hot=use_hot || b.experts.mixed_prefix();
    // Calibration and traced runs still need per-row host routing data.
    bool resident=true;
    for (int i=0;resident && i<40;++i) resident=b.experts.resident(i);
    if(inputs.size()>size_t(b.cap-b.position)) throw std::invalid_argument("prompt exceeds context");
    for(const auto& x:inputs)
        if(x.size()!=width) throw std::invalid_argument("invalid CUDA input");
    std::vector<Vec> result;
    result.reserve(inputs.size());
    while(!inputs.empty()) {
        // Keep a full eight-position projection tile per half. Preserve
        // one dense stream and strict A0 B0 A1 B1 order for GDN and KV.
        // A resident bank has no host dispatch to overlap. Fill one tile
        // before starting another so more prompt rows can share experts.
        bool split=!resident && use_hot && b.io.ready && inputs.size()>=16;
        int n=int(std::min<size_t>(split ? 2*panel : panel,inputs.size()));
        int second=split ? n/2 : 0;
        int first=n-second;
        auto fill=[&](int slot,int offset,int rows) {
            auto& h=b.io.host[slot];
            h.header={};
            h.header.position=b.position+offset;
            for (int k=0;k<rows;++k)
                std::copy_n(inputs[offset+k].data(),width,h.residual+k*width);
        };
        fill(0,0,first);
        if (second) fill(1,first,second);
        if (resident && !b.trace) b.resident_tiles(first,second);
        else for (int i=0;i<40;++i) {
            b.layer(i,first,use_hot || resident,0,second);
            if (second) b.layer(i,second,use_hot,1,first);
        }
        for (int k=0;k<n;++k) {
            int slot=k>=first;
            result.push_back(b.finish(b.io.host[slot].residual+(k-slot*first)*width));
        }
        b.position+=n;
        inputs=inputs.subspan(n);
    }
    return result;
}
void CudaBackbone::report(std::ostream& o) const {
    auto& b=*impl_;
    o<<"backbone positions="<<b.position<<" dense_ms="<<b.dense_ms<<" experts_ms="<<b.moe_ms<<'\n';
    auto report=[&](const char* phase,const auto& rows) {
        for(int i=0;i<40;++i) {
            const auto& p=rows[i];
            if (!p.rows) continue;
            o<<"timing phase="<<phase<<" layer="<<i<<" rows="<<p.rows
             <<" router_ready_ms="<<p.router_ready_ms<<" top8_ms="<<p.top8_ms
             <<" moe_ms="<<p.moe_ms<<" enqueue_ms="<<p.times.enqueue_ms
             <<" host_ms="<<p.times.host_ms<<" join_ms="<<p.times.join_ms
             <<" hot_hits="<<p.times.hits<<'\n';
        }
    };
    report("prefill",b.profile.prefill);
    report("decode",b.profile.decode);
    b.experts.report(o);
}
}
