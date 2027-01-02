#include <cstdlib>
#include "experts.hpp"
#ifdef FD3_SSD_LAB
#include "ssd_cache.hpp"
#endif
#include "dispatch.hpp"
#include "expert_team.hpp"
#include "hot_layout.hpp"
#include "resident_slots.cuh"
#include "cuda_common.cuh"
#include "cuda_shared.cuh"
#include "expert_quant.cuh"
#include "expert_math.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <ostream>

namespace fd3 {
namespace {
using gpu::check;
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
double lap(Clock::time_point& previous) {
    auto now=Clock::now();
    double ms=std::chrono::duration<double,std::milli>(now-previous).count();
    previous=now;
    return ms;
}
bool q8_experts(const Model& model) {
    return model["model.language_model.layers.0.mlp.experts.gate_proj.weight"].type==8;
}

struct Selection {
    int slots[8];
};

using gpu::Activation;
using gpu::row_dot;

struct Pair { int slot, rank; };

// Page addresses live in unused decode scratch. Graphs retain the address
// of this directory, never a pointer into another lane's attention cache.
struct Paged {
    const int* slots;
    const Byte* const* pages;
    int base;
    __device__ const Byte* resolve(const Byte* bank) const {
        int slot=slots[blockIdx.y];
        if (slot<0) return nullptr;
        return slot<base ? bank+size_t(slot)*(3*4096*expert_block<false>) : pages[slot-base];
    }
};

template<bool q8,int lanes=32,class Routes>
__global__ void gated(const Byte* bank, Routes selection, const Activation* input, float* mid) {
    constexpr size_t projection=4096*expert_block<q8>, stride=3*projection;
    int j = (blockIdx.x*blockDim.x+threadIdx.x)/lanes;
    int slot=0;
    if constexpr (std::is_same_v<Routes,Paged>) {
        bank=selection.resolve(bank);
        if (!bank) return;
    } else if constexpr (std::is_same_v<Routes,Selection>) slot=selection.slots[blockIdx.y];
    else if constexpr (std::is_same_v<Routes,int*>) {
        slot=selection[blockIdx.y];
        if (slot<0) return;
    } else {
        slot=selection[blockIdx.y].slot;
        input+=(selection[blockIdx.y].rank/8)*8;
    }
    auto gate = bank + size_t(slot)*stride + j*8*expert_block<q8>;
    float g = row_dot<8,false,q8,lanes>(gate,input);
    float u = row_dot<8,false,q8,lanes>(gate+projection,input);
    if (threadIdx.x%lanes==0) mid[blockIdx.y*512+j] = expert_activation(g,u);
}

template<bool q8,class Routes>
__global__ void down(const Byte* bank, Routes selection, const Activation* mid, float* output) {
    constexpr size_t projection=4096*expert_block<q8>, stride=3*projection;
    int j = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int slot=0;
    if constexpr (std::is_same_v<Routes,Paged>) {
        bank=selection.resolve(bank);
        if (!bank) return;
    } else if constexpr (std::is_same_v<Routes,Selection>) slot=selection.slots[blockIdx.y];
    else if constexpr (std::is_same_v<Routes,int*>) {
        slot=selection[blockIdx.y];
        if (slot<0) return;
    } else slot=selection[blockIdx.y].slot;
    auto p = bank + size_t(slot)*stride + 2*projection+j*2*expert_block<q8>;
    float y = row_dot<2,false,q8>(p,mid+blockIdx.y*2);
    if (threadIdx.x%32==0) output[blockIdx.y*2048+j] = y;
}

// The prompt maps (token,rank) pairs. Decode shares one input across
// all ranks. The two packing launches use scratch outside the KV directory.
template<class Routes>
void project(bool q8,const Byte* bank, Routes routes, const float* x, float* mid, float* y,
             float* scratch, int tokens, int ranks, const int* slots, cudaStream_t stream) {
    auto input=reinterpret_cast<Activation*>(scratch);
    auto hidden=input+8*tokens;
    if (x) gpu::pack_activation<<<8*tokens,64,0,stream>>>(x,input,nullptr);
    if (q8) gated<true><<<dim3(128,ranks),128,0,stream>>>(bank,routes,input,mid);
    else if (!x) gated<false,16><<<dim3(128,ranks),64,0,stream>>>(bank,routes,input,mid);
    else gated<false><<<dim3(128,ranks),128,0,stream>>>(bank,routes,input,mid);
    gpu::pack_activation<<<2*ranks,64,0,stream>>>(mid,hidden,slots);
    if (q8) down<true><<<dim3(512,ranks),128,0,stream>>>(bank,routes,hidden,y);
    else down<false><<<dim3(512,ranks),128,0,stream>>>(bank,routes,hidden,y);
}

// A fully resident layer is independent of the host dispatch queue.
// The ordered FMA chain mirrors expert_quant::accumulate_ranks.
__global__ void fold_resident(const float* rows,const float* probs,const float* x,float* y,
                              Experts::SharedOutput shared) {
    int j=blockIdx.x*128+threadIdx.x;
    x+=blockIdx.y*2048;
    y+=blockIdx.y*2048;
    rows+=blockIdx.y*8*2048;
    probs+=blockIdx.y*8;
    float v=__fmaf_rn(shared.gate[blockIdx.y],shared.values[blockIdx.y*2048+j],x[j]);
    #pragma unroll
    for (int k=0;k<8;++k) v=__fmaf_rn(probs[k],rows[k*2048+j],v);
    y[j]=v;
}

// Only transfer ranks present on this device. Each block writes
// consecutive words into the mapped host buffer, fenced by the same graph.
__global__ void publish(const int* slots,const float4* src,float4* dst) {
    if (slots[blockIdx.y]<0) return;
    int j=(blockIdx.y*4+blockIdx.x)*128+threadIdx.x;
    dst[j]=src[j];
}

// Issue one read per L2 sector. These loads affect cache residency only.
template<bool feedback=false>
__global__ void lookahead(const int* slots,const Byte* p) {
    if constexpr (feedback) {
        if (!*slots) return;
    } else {
        int misses=0;
        #pragma unroll
        for (int i=0;i<8;++i) misses+=!slots || slots[i]<0;
        if (misses<4) return;
    }
    auto addr=reinterpret_cast<const volatile unsigned*>(p);
    (void)addr[(blockIdx.x*256+threadIdx.x)*8];
}

struct Pinned {
    Byte* ptr = nullptr;
    Byte* mapped = nullptr;
    explicit Pinned(size_t bytes) {
        if (!bytes) return;
        check(cudaHostAlloc(&ptr,bytes,cudaHostAllocMapped));
        auto result=cudaHostGetDevicePointer(&mapped,ptr,0);
        if (result!=cudaSuccess) {
            cudaFreeHost(ptr);
            check(result);
        }
    }
    ~Pinned() { if (ptr) cudaFreeHost(ptr); }
};

struct Bank {
    const Byte* weights[3];
    std::unique_ptr<Byte[]> packed;
    int slot[256];
    int resident[256];
    uint64_t age[256]{}, prompt_hits=0, prompt_pairs=0;
    uint64_t calls=0, hits=0, warm_calls=0, split_calls=0;
    Bank() {
        std::fill_n(slot,256,-1);
        std::fill_n(resident,256,-1);
    }
};
constexpr size_t max_pairs=Experts::max_prompt_pairs;
constexpr size_t prompt_rows=max_pairs*(512+2048+sizeof(Pair)/sizeof(float));
constexpr size_t packed_words=sizeof(Activation)/sizeof(float);
static_assert(sizeof(Activation)%sizeof(float)==0);
// Resident prompts also store one slot and one probability per rank.
constexpr size_t prompt_work=prompt_rows+max_pairs*(3*packed_words+2);
constexpr size_t workspace=2048+512*8+2048*8+24*packed_words;
} // namespace

size_t Experts::budget(const Model& model, int cpu_layers, int slots) {
    if (cpu_layers<0 || cpu_layers>40 || slots<0 || slots>256 || (cpu_layers<40 && slots<8) ||
        (cpu_layers==40 && slots && FD3_HOST_Q3_PERCENT))
        throw std::invalid_argument("invalid CPU prefix or expert capacity");
    const bool q8=q8_experts(model);
    if (q8 && FD3_HOST_Q3_PERCENT)
        throw std::invalid_argument("Q8_0 experts do not support Q3 host repacking");
    const size_t projection=expert_projection(q8), stride=3*projection;
    for (int i=0; i<40; ++i)
        for (auto part : {"gate","up","down"}) {
            auto name = "model_weights/model.language_model.layers."+std::to_string(i)+
                        ".mlp.experts."+part+"_proj.weight";
            if (model[name].type!=(q8 ? 8 : 12) || model[name].bytes!=256*projection)
                throw std::invalid_argument("hybrid experts require uniform Q4_K or Q8_0: "+name);
        }
    if (!slots) return 0;
    if (cpu_layers==40)
        return 40*slots*stride+prompt_work*sizeof(float)+(40*256+8)*sizeof(int);
    return (40-cpu_layers)*slots*stride+workspace*sizeof(float);
}

struct Experts::Impl {
    const bool q8;
    const size_t projection=expert_projection(q8), stride=3*projection;
    int cpu, capacity;
    bool hot, adaptive, frozen=false;
    ExpertTeam team{1};
    struct Sample {
        int layer, ids[8];
        unsigned mask;
        alignas(64) float input[2048];
    };
    bool recording=false;
    double capture_host=0, capture_join=0;
    std::vector<Sample> samples;
    HostBatch host_batch;
#ifdef FD3_SSD_LAB
    std::unique_ptr<SsdCache> disk;
#endif
    HostWeights view(int layer, const int* ids, int count, const int* slots=nullptr,
                     unsigned mask=0, bool decode=false) {
        HostWeights result{banks[layer].weights,q8};
#ifdef FD3_SSD_LAB
        if (disk) result.rows=disk->acquire(layer,ids,count,slots,mask,decode);
#endif
        return result;
    }
    HotOffsets offsets{};
    int slots_in(int layer) const { return offsets[layer+1]-offsets[layer]; }
    double freeze_ms=0;
    int uploaded=0;
    std::vector<uint32_t> profile;
    Bank banks[40];
    std::shared_ptr<gpu::Device<Byte>> cache;
    gpu::Device<int> routes;
    gpu::Device<float> work;
    Pinned stage;
    cudaStream_t stream = nullptr;

    std::unique_ptr<KvLease> lease;
    const Byte** directory() {
        constexpr size_t start=8*(512+2048)+16;
        static_assert((prompt_rows-start)*sizeof(float)>=
                      KvLease::banks*(12288/KvLease::rows)*sizeof(Byte*));
        return reinterpret_cast<const Byte**>(work.get()+start);
    }
    uint32_t feedback;
    struct Timer {
        cudaEvent_t event{};
        explicit Timer(bool enabled) { if (enabled) check(cudaEventCreate(&event)); }
        ~Timer() { if (event) cudaEventDestroy(event); }
    };
    Timer gpu_start, gpu_end;
    double capture_gpu=0;
    unsigned capture_ranks=0, capture_calls=0;
    int forced_cap=-1;
    DispatchPolicy policy;
    Dispatch decision{};
    std::atomic<bool> decoding{false};
    bool audio=false;
    int position=0;
    std::ostream* trace=nullptr;
    // Reuse the idle prompt scratch after the eight published expert rows.
    // Both host and GPU addresses are lane-local and fixed across capture.
    static DispatchWire* wire(Byte* ptr) {
        constexpr size_t offset=8*2048*sizeof(float);
        static_assert(offset+sizeof(DispatchWire)<=prompt_rows*sizeof(float));
        return reinterpret_cast<DispatchWire*>(ptr+offset);
    }
    Impl(const Model& model, int cpu_layers, int slots, bool dynamic_slots, uint32_t flags) :
        q8(q8_experts(model)), cpu(cpu_layers), capacity(slots), hot(cpu==40 && capacity>0), adaptive(dynamic_slots),
        cache(std::make_shared<gpu::Device<Byte>>((hot ? 40 : 40-cpu)*capacity*stride)),
        routes(hot ? 40*256+8 : 0),
        work(hot ? prompt_work : capacity ? workspace : 0), stage(hot ? prompt_rows*sizeof(float) : cpu<40 ? 8*stride : 0),
        lease(flags & FD3_KV_LEASE ? std::make_unique<KvLease>() : nullptr),
        feedback(flags & (FD3_OBSERVE|FD3_BALANCE|FD3_GUARD_L2|FD3_KV_LEASE)),
        gpu_start(flags & FD3_TIME_EXPERTS), gpu_end(flags & FD3_TIME_EXPERTS) {
        for (int i=0; i<40; ++i) {
            int k=0;
            for (auto part : {"gate","up","down"})
                banks[i].weights[k++] = model["model_weights/model.language_model.layers."+
                    std::to_string(i)+".mlp.experts."+part+"_proj.weight"].data;
            if (i<cpu) banks[i].packed=Experts::prepare(banks[i].weights);
        }
#ifdef FD3_SSD_LAB
        disk=SsdCache::open(model, !q8 && cpu==40 && hot && !feedback && !lease && !FD3_HOST_Q3_PERCENT);
#endif
        for (int i=0;i<=40;++i) offsets[i]=i*capacity;
        if (hot) {
            check(cudaMemset(routes.get(),0xff,(40*256+8)*sizeof(int)));
            check(cudaStreamSynchronize(nullptr));
        }
        if (capacity) check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    Impl(const Impl& src, ShareWeights)
        : q8(src.q8), cpu(src.cpu), capacity(src.capacity), hot(src.hot), adaptive(src.adaptive),
          frozen(src.frozen), offsets(src.offsets), cache(src.cache),
          routes(hot ? 40*256+8 : 0), work(hot ? prompt_work : 0),
          stage(hot ? prompt_rows*sizeof(float) : 0), feedback(src.feedback),
          gpu_start(src.gpu_start.event!=nullptr), gpu_end(src.gpu_end.event!=nullptr) {
        for (int i=0;i<40;++i) {
            auto& b=banks[i];
            const auto& from=src.banks[i];
            std::copy_n(from.weights,3,b.weights);
            std::copy_n(from.slot,256,b.slot);
            std::copy_n(from.resident,256,b.resident);
        }
        if (hot) {
            // The trailing eight rank slots are scratch, private to this stream.
            check(cudaMemcpy(routes.get(),src.routes.get(),40*256*sizeof(int),cudaMemcpyDeviceToDevice));
            check(cudaStreamSynchronize(nullptr));
            check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        }
    }
    ~Impl() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }

    // Stage one layer per calibration step after 32 observations. The new
    // partial placement only takes effect on the next request. A fully
    // resident static bank can be activated at the next frame boundary.
    // Set quotas from a common window, then rank each bank at upload time
    // exactly as in uniform mode.
    void stage_until(int end) {
        if (uploaded>=end) return;
        auto start=std::chrono::steady_clock::now();
        if (adaptive && !uploaded) {
            if (!feedback && capacity>=240 && capacity<256 && !profile.empty())
                offsets=grouped_offsets(capacity,[&](int i,int j){ return profile[256*i+j]; });
            else offsets=hot_offsets(capacity,[&](int i,int j){ return banks[i].age[j]; });
        }
        for (;uploaded<end; ++uploaded) {
            int layer=uploaded;
            Bank& b=banks[layer];
            int count=slots_in(layer);
            std::iota(b.resident,b.resident+256,0);
            std::partial_sort(b.resident,b.resident+count,b.resident+256,[&](int a,int c) {
                auto score=[&](int id) { return profile.empty() ? b.age[id] : profile[layer*256+id]; };
                auto left=score(a), right=score(c);
                return left==right ? a<c : left>right;
            });
            auto upload=view(layer,b.resident,count);
            for (int k=0; k<count; ++k) {
                int id=b.resident[k];
                b.slot[id]=k;
                Byte* dest=cache->get()+size_t(offsets[layer]+k)*stride;
                for (int p=0; p<3; ++p)
                    check(cudaMemcpyAsync(dest+p*projection,upload.get(id,p),
                                          projection,cudaMemcpyHostToDevice,stream));
            }
#ifdef FD3_SSD_LAB
            // A mapped cache may trim the previous upload on its next acquire.
            if (disk) check(cudaStreamSynchronize(stream));
#endif
        }
        check(cudaStreamSynchronize(stream));
        freeze_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    void freeze() {
        if (!hot || frozen || !banks[39].calls) return;
        stage_until(40);
        std::array<int,40*256> table;
        for (int i=0;i<40;++i) {
            auto& b=banks[i];
            b.warm_calls=b.calls;
            for (int j=0;j<256;++j)
                table[256*i+j]=b.slot[j]<0 ? -1 : offsets[i]+b.slot[j];
        }
        check(cudaMemcpyAsync(routes.get(),table.data(),sizeof(table),cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
#ifdef FD3_SSD_LAB
        if (disk) disk->device_residency(table.data());
#endif
        frozen=true;
    }

    // Reuse the same resident expert rows across all causal prompt positions.
    // The CUDA stream gathers hits while CPU workers compute the complement.
    void prompt(int layer,int n,const float* inputs,const int* ids,const float* probs,
                float* residual,const float* device_inputs,Timing* timing) try {
        auto t=timing ? Clock::now() : Clock::time_point{};
        Bank& b=banks[layer];
        auto pairs=reinterpret_cast<Pair*>(stage.ptr);
        int count=0;
        for (int i=0;i<n*8;++i) {
            int slot=b.slot[ids[i]];
            if (slot>=0) pairs[count++]={slot,i};
        }
        b.prompt_pairs+=n*8;
        if (!count) {
            host_batch.run(team,view(layer,ids,n*8),n,inputs,ids,probs,residual);
            if (timing) timing->host_ms+=lap(t);
            return;
        }
        auto routes=reinterpret_cast<Pair*>(work.get());
        float* mid=reinterpret_cast<float*>(routes+max_pairs);
        float* device_out=mid+512*count;
        float* results=reinterpret_cast<float*>(pairs+count);
        const Byte* bank=cache->get()+size_t(offsets[layer])*stride;
        check(cudaMemcpyAsync(routes,pairs,sizeof(Pair)*count,cudaMemcpyHostToDevice,stream));
        project(q8,bank,routes,device_inputs,mid,device_out,work.get()+prompt_rows,n,count,nullptr,stream);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(results,device_out,count*2048*sizeof(float),cudaMemcpyDeviceToHost,stream));
        if (timing) {
            timing->hits+=count;
            timing->enqueue_ms+=lap(t);
        }
        auto other=host_batch.run(team,view(layer,ids,n*8,b.slot),n,inputs,ids,probs,residual,b.slot);
        if (timing) timing->host_ms+=lap(t);
        check(cudaStreamSynchronize(stream));
        if (timing) timing->join_ms+=lap(t);
        // GPU results are compacted in rank order. Resolve their offsets
        // once before workers combine independent prompt positions.
        std::array<const float*,8> rows[max_pairs/8];
        int hit=0;
        for (int r=0;r<n*8;++r)
            rows[r/8][r%8]=b.slot[ids[r]]>=0 ? results+(hit++)*2048 : other+r*2048;
        team.run(n,[&](int i) noexcept {
            Experts::merge(rows[i],probs+i*8,residual+i*2048);
        });
        b.prompt_hits+=count;
    } catch (...) {
        // Host scratch allocation can fail after the first copy is queued.
        // Release the caller's input tile and our staging buffer together.
        cudaStreamSynchronize(stream);
        throw;
    }

    void split(int layer, const float* input, const int* ids, const float* probs, float* residual,
               cudaStream_t queue,Timing* timing) {
        auto t=timing ? Clock::now() : Clock::time_point{};
        Bank& b=banks[layer];
        int count=0;
        unsigned mask=0, resident=0;
        auto control=feedback ? wire(stage.ptr) : nullptr;
        int limit=feedback ? decision.cap : 8;
        for (int j=0; j<8; ++j) {
            if ((lease ? lease->table[layer*256+ids[j]] : b.slot[ids[j]])<0) continue;
            resident|=1u<<j;
            if (count<limit) { ++count; mask|=1u<<j; }
        }
        b.hits+=count;
        if (count) ++b.split_calls;
        float* pinned=reinterpret_cast<float*>(stage.ptr);
        alignas(64) float outputs[8*2048];
        double host_before=0, join_before=0;
        if (timing) {
            timing->hits+=count;
            timing->enqueue_ms+=lap(t);
            host_before=timing->host_ms;
            join_before=timing->join_ms;
        }
        // Even an all-GPU layer closes the previous layer's prediction.
        auto weights=view(layer,ids,8,nullptr,mask,true);
#ifdef FD3_SSD_LAB
        if (disk && layer<39) disk->hint(layer+1,input,banks[layer+1].slot);
#endif
        bool sample=recording;
        if (recording && count<8) {
            auto& row=samples.emplace_back();
            row.layer=layer;
            row.mask=mask;
            std::copy_n(ids,8,row.ids);
            std::copy_n(input,2048,row.input);
        }
        // Keep the same eight decoder steps even when every rank is resident.
        if (sample && ++capture_calls==40*8) recording=false;
        auto sampled=sample ? Clock::now() : Clock::time_point{};
        if (count<8) Experts::host_split(team,weights,input,ids,mask,outputs);
        if (sampled!=Clock::time_point{}) capture_host+=lap(sampled);
        if (timing) timing->host_ms+=lap(t);
        check(cudaStreamSynchronize(queue));
        if (sampled!=Clock::time_point{}) {
            capture_join+=lap(sampled);
            capture_ranks+=count;
            if (gpu_start.event) {
                float ms=0;
                check(cudaEventElapsedTime(&ms,gpu_start.event,gpu_end.event));
                capture_gpu+=ms;
            }
        }
        if (timing) timing->join_ms+=lap(t);
        if (feedback) {
            if (mask!=control->mask) throw std::logic_error("CPU and GPU rank masks disagree");
            double host=timing->host_ms-host_before, join=timing->join_ms-join_before;
            if (trace) *trace<<"dispatch "<<position<<' '<<layer
                <<" resident="<<resident<<" gpu="<<control->mask<<" cpu="<<(255u^mask)
                <<" cap="<<limit<<" threshold="<<decision.min_misses<<" l2="<<control->read
                <<" audio="<<audio<<" host_ms="<<host<<" join_ms="<<join<<'\n';
            policy.observe(8-count,host,join);
        }
        std::array<const float*,8> rows;
        for (int j=0; j<8; ++j) rows[j]=(mask&(1u<<j) ? pinned : outputs)+j*2048;
        Experts::merge(rows,probs,residual);
    }

    void execute(int layer, const float* input, const int* ids, const float* probs, float* residual) {
        Bank& b = banks[layer];
        Byte* bank = cache->get() + size_t(layer-cpu)*capacity*stride;
        float* x = work.get();
        float* mid = x+2048;
        float* y = mid+8*512;
        check(cudaMemcpyAsync(x,input,2048*sizeof(float),cudaMemcpyHostToDevice,stream));
        Selection selection;
        // Protect all hits before evicting anything, including the final
        // selected ID. One completed call fences every slot and staging page.
        for (int j=0; j<8; ++j) {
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
        project(q8,bank,selection,x,mid,y,y+8*2048,1,8,nullptr,stream);
        check(cudaGetLastError());
        // Uploads and copy-back are ordered on the same stream.
        auto out=reinterpret_cast<float*>(stage.ptr);
        check(cudaMemcpyAsync(out,y,8*2048*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        std::array<const float*,8> rows;
        for (int j=0;j<8;++j) rows[j]=out+j*2048;
        Experts::merge(rows,probs,residual);
    }
};

Experts::Experts(const Model& model, int cpu_layers, int slots, bool adaptive, uint32_t flags) {
    budget(model,cpu_layers,slots);
    if ((flags & FD3_KV_LEASE) && q8_experts(model))
        throw std::invalid_argument("KV leasing requires Q4_K expert pages");
    // The immutable GGUF remains live. Budget the additional CPU bank
    // against memory available *after* any model preload.
    const size_t bytes = size_t(cpu_layers)*256*FD3_HOST_Q3_PERCENT/100*3*4096*112;
    if (bytes) require_host_memory(bytes,"CPU expert repack");
    impl_=std::make_unique<Impl>(model,cpu_layers,slots,adaptive,flags);
}
Experts::Experts(Experts& source, ShareWeights tag) {
    auto& src=*source.impl_;
    if (src.cpu!=40 || FD3_HOST_Q3_PERCENT)
        throw std::invalid_argument("shared sessions require a static expert bank");
#ifdef FD3_SSD_LAB
    if (src.disk) throw std::logic_error("SSD experiment requires a single session");
#endif
    src.freeze();
    if (src.hot && !src.frozen) throw std::logic_error("warm up with at least two audio frames before sharing experts");
    impl_=std::make_unique<Impl>(src,tag);
}
Experts::~Experts() = default;
double Experts::tune(unsigned op,const uint32_t* c) {
    auto& h=*impl_;
    if (op==18) return h.capture_calls;
    if (op==17) return h.capture_ranks;
    if (op==6) {
        if (!h.gpu_start.event) throw std::logic_error("expert timing disabled");
        return h.capture_gpu;
    }
    if (op>=7 && op<=16) {
        if (h.feedback!=FD3_BALANCE) throw std::logic_error("requires BALANCE");
        h.forced_cap=op==16 ? -1 : int(op)-7;
        return 0;
    }
    if (op==4) return h.capture_host;
    if (op==5) return h.capture_join;
    if (op==1 || op==3) {
        h.capture_gpu=h.capture_host=h.capture_join=0;
        h.capture_calls=h.capture_ranks=0;
        h.recording=op==1;
        std::vector<Impl::Sample>().swap(h.samples);
        if (h.recording) h.samples.reserve(320);
        return 0;
    }
    h.recording=false;
    ExpertSchedule cfg{c[0],c[1],c[2],bool(c[3]),bool(c[4]),bool(c[5]),bool(c[6])};
    h.team.configure(cfg);
    resize_team(c[7],false);
    if (op==0) return 0;
    if (h.samples.empty()) throw std::logic_error("no split routes captured");
    alignas(64) float out[8*2048];
    auto start=Clock::now();
    for (auto& row:h.samples) {
        auto weights=h.view(row.layer,row.ids,8,nullptr,row.mask,true);
        host_split(h.team,weights,row.input,row.ids,row.mask,out);
    }
    return lap(start);
}

void Experts::rank_experts(std::span<const uint32_t> counts) {
    if (counts.empty()) return;
    if (counts.size()!=40*256 || impl_->uploaded) throw std::invalid_argument("invalid expert ranking");
    impl_->profile.assign(counts.begin(),counts.end());
}

bool Experts::uses_ssd() const {
#ifdef FD3_SSD_LAB
    return bool(impl_->disk);
#else
    return false;
#endif
}

bool Experts::frozen() const { return impl_->frozen; }
bool Experts::mixed_prefix() const {
    const auto& h=*impl_;
    if (!h.frozen || (h.feedback & ~uint32_t(FD3_BALANCE)) || h.capacity==256) return false;
#ifdef FD3_SSD_LAB
    if (h.disk) {
        const char* value=std::getenv("FD3_SSD_PREFIX");
        return value && value[0]=='1' && !value[1];
    }
#endif
    return true;
}

bool Experts::wide_prefill() const {
    const auto& h=*impl_;
    return h.frozen && h.hot && h.capacity<256 && !h.q8 && !(h.feedback & ~uint32_t(FD3_BALANCE)) &&
           h.cache.use_count()==1 && !uses_ssd();
}

bool Experts::resident(int layer) const {
    auto& h=*impl_;
    return h.hot && h.frozen && !h.feedback && h.slots_in(layer)==256;
}

Experts::ResidentBank Experts::resident_bank(int* table,cudaStream_t stream) {
    check(cudaMemcpyAsync(table,impl_->routes.get(),40*256*sizeof(int),cudaMemcpyDeviceToDevice,stream));
    check(cudaStreamSynchronize(stream));
    return {impl_->cache->get(),impl_->q8};
}

namespace {
// Pair equal resident offsets across rows. Keep output indexed by original
// rank so that both quantization and the eight ordered FMAs stay unchanged.
__global__ void pair_rows(const int* slots,Pair* pairs,unsigned* stats) {
    int i=threadIdx.x;
    __shared__ int ids[Experts::max_prompt_pairs];
    ids[i]=slots[i];
    __syncthreads();
    int before=0, next=-1;
    for (int j=0;j<int(blockDim.x);++j) {
        if (ids[i]==ids[j]) {
            before+=j<i;
            if (j>i && next<0) next=j;
        }
    }
    pairs[i]={before%2 ? -1 : ids[i],next};
    if (stats && before%2) atomicAdd(stats,1u);
}

template<bool up,bool q8,int lanes>
__global__ void paired_projection(const Byte* bank,const Pair* pairs,const Activation* input,
                                   float* output) {
    int i=blockIdx.y;
    auto [slot,other]=pairs[i];
    if (slot<0) return;
    constexpr int blocks=up ? 8 : 2;
    constexpr int rows=up ? 512 : 2048;
    int j=((blockIdx.z*gridDim.x+blockIdx.x)*blockDim.x+threadIdx.x)/lanes;
    constexpr size_t projection=4096*expert_block<q8>, stride=3*projection;
    auto w=bank+size_t(slot)*stride+(up ? 0 : 2*projection)+j*blocks*expert_block<q8>;
    auto x=input+(up ? i/8 : i)*blocks;
    float a,b;
    if (other<0) {
        a=row_dot<blocks,false,q8,lanes,!q8>(w,x);
        if constexpr (up) a=expert_activation(a,row_dot<blocks,false,q8,lanes,!q8>(w+projection,x));
    } else {
        auto y=input+(up ? other/8 : other)*blocks;
        a=row_dot<blocks,true,q8,lanes,!q8>(w,x,y,&b);
        if constexpr (up) {
            float v;
            float u=row_dot<blocks,true,q8,lanes,!q8>(w+projection,x,y,&v);
            a=expert_activation(a,u);
            b=expert_activation(b,v);
        }
        if (threadIdx.x%lanes==0) output[other*rows+j]=b;
    }
    if (threadIdx.x%lanes==0) output[i*rows+j]=a;
}

// Visit a slice of each expert before moving to its next slice. Repeated
// pairs can reuse those rows in L2 without permuting the output ranks.
template<bool up,bool q8>
void project_pairs(const Byte* bank,const Pair* pairs,const Activation* x,float* out,
                   int ranks,cudaStream_t stream) {
    constexpr int rows=up ? 512 : 2048;
    constexpr int lanes=q8 ? 32 : 16;
    const int slices=!q8 && ranks>=128 ? 4 : 1;
    dim3 grid(rows*lanes/128/slices,ranks,slices);
    paired_projection<up,q8,lanes><<<grid,128,0,stream>>>(bank,pairs,x,out);
}

__global__ void index_rows(const int* slots,Pair* pairs) {
    int i=threadIdx.x;
    pairs[i]={slots[i],i};
}
}

void Experts::capture_group(ResidentBank bank,const int* table,int count,const float* logits,
                            const float* input,float* residual,float* work,cudaStream_t stream,bool paired,
                            unsigned* stats,SharedOutput shared) {
    static_assert(4+512+2048+3*packed_words<=group_words);
    const int ranks=count*8;
    auto slots=reinterpret_cast<int*>(work);
    auto pairs=reinterpret_cast<Pair*>(slots+ranks);
    float* probs=reinterpret_cast<float*>(pairs+ranks);
    float* mid=probs+ranks;
    float* out=mid+ranks*512;
    gpu::resident_slots<false,true><<<count,32,0,stream>>>(logits,table,slots,
                                                         nullptr,nullptr,nullptr,probs);
    float* scratch=out+ranks*2048;
    if (paired) {
        pair_rows<<<1,ranks,0,stream>>>(slots,pairs,stats);
        auto x=reinterpret_cast<Activation*>(scratch);
        auto hidden=x+8*count;
        auto run=[&]<bool q8>() {
            gpu::pack_activation<!q8><<<8*count,64,0,stream>>>(input,x,nullptr);
            project_pairs<true,q8>(bank.data,pairs,x,mid,ranks,stream);
            gpu::pack_activation<!q8><<<2*ranks,64,0,stream>>>(mid,hidden,nullptr);
            project_pairs<false,q8>(bank.data,pairs,hidden,out,ranks,stream);
        };
        if (bank.q8) run.operator()<true>();
        else run.operator()<false>();
    } else {
        index_rows<<<1,ranks,0,stream>>>(slots,pairs);
        project(bank.q8,bank.data,pairs,input,mid,out,scratch,count,ranks,nullptr,stream);
    }
    fold_resident<<<dim3(16,count),128,0,stream>>>(out,probs,residual,residual,shared);
}

void Experts::resident_prompt(int layer,int count,const float* logits,const float* input,
                              float* residual,cudaStream_t stream,SharedOutput shared) {
    static_assert(prompt_work>=max_pairs*(4+512+2048+3*packed_words));
    auto& h=*impl_;
    // Consecutive prompt positions can hit the same expert. Share its
    // packed weights but keep separate dot products and original ranks.
    capture_group({h.cache->get(),h.q8},h.routes.get()+layer*256,count,logits,input,
                  residual,h.work.get(),stream,!h.q8 && count>=16,nullptr,shared);
}

// The shared expert has no routing dependency. Run its down projection
// in the same grid as the Top-8 and the eight independent input blocks.
static __global__ void prepare_decode(const float* logits,const int* table,int* slots,float* probs,
                                      const float* x,Activation* packed,const Byte* down,
                                      const float* hidden,float* output) {
    if (!blockIdx.x) {
        if (threadIdx.x<32)
            gpu::select_slots<false,true>(logits,table,slots,nullptr,nullptr,nullptr,probs);
    } else if (blockIdx.x<=8) {
        gpu::pack_block(x,packed,blockIdx.x-1);
    } else {
        int row=(blockIdx.x-9)*2+threadIdx.x/32;
        float v=gpu::shared_row<512,2048,false>(down,hidden,row);
        if (threadIdx.x%32==0) output[row]=v;
    }
}

void Experts::capture_resident(int layer,const float* logits,const float* input,
                               float* residual,float* destination,cudaStream_t stream,SharedOutput shared,
                               const Byte* down,const float* activation) {
    if (!resident(layer)) throw std::logic_error("incomplete expert bank");
    auto& h=*impl_;
    int* slots=h.routes.get()+40*256;
    float* mid=h.work.get();
    float* out=mid+8*512;
    float* probs=out+8*2048;
    static_assert(prompt_rows>=8*(512+2048)+8);
    float* scratch=h.work.get()+prompt_rows;
    prepare_decode<<<9+1024,64,0,stream>>>(logits,h.routes.get()+layer*256,slots,probs,input,
        reinterpret_cast<Activation*>(scratch),down,activation,shared.values);
    project(h.q8,h.cache->get(),slots,nullptr,mid,out,scratch,1,8,slots,stream);
    fold_resident<<<16,128,0,stream>>>(out,probs,residual,destination,shared);
}

void Experts::capture(int layer,const float* logits,const float* input,const Dispatch* decision,cudaStream_t stream,
                      const Byte* next,int bytes) {
    auto& h=*impl_;
    if (!h.hot) {
        if (bytes>=8192) lookahead<<<bytes/8192,256,0,stream>>>(nullptr,next);
        return;
    }
    int* slots=h.routes.get()+40*256;
    float* mid=h.work.get();
    float* out=mid+8*512;
    int* read=reinterpret_cast<int*>(out+8*2048);
    if (h.gpu_start.event) check(cudaEventRecordWithFlags(h.gpu_start.event,stream,cudaEventRecordExternal));
    if (h.feedback)
        gpu::resident_slots<true><<<1,32,0,stream>>>(logits,h.routes.get()+layer*256,slots,
                                                    decision,Impl::wire(h.stage.mapped),bytes>=8192 ? read : nullptr);
    else gpu::resident_slots<<<1,32,0,stream>>>(logits,h.routes.get()+layer*256,slots);
    if (h.lease) {
        Paged selection{slots,h.directory(),40*h.capacity};
        project(h.q8,h.cache->get(),selection,input,mid,out,h.work.get()+prompt_rows,1,8,slots,stream);
    } else {
        project(h.q8,h.cache->get(),slots,input,mid,out,h.work.get()+prompt_rows,1,8,slots,stream);
    }
    publish<<<dim3(4,8),128,0,stream>>>(slots,reinterpret_cast<float4*>(out),
                                      reinterpret_cast<float4*>(h.stage.mapped));
    if (h.gpu_end.event) check(cudaEventRecordWithFlags(h.gpu_end.event,stream,cudaEventRecordExternal));
    if (bytes>=8192) {
        if (h.feedback) lookahead<true><<<bytes/8192,256,0,stream>>>(read,next);
        else lookahead<<<bytes/8192,256,0,stream>>>(slots,next);
    }
}


void Experts::dac_active(bool active) { impl_->decoding.store(active,std::memory_order_relaxed); }
void Experts::plan(int position, std::ostream* trace, Dispatch& input) {
    auto& h=*impl_;
    if (!h.feedback) return;
    h.position=position;
    h.trace=trace;
    auto* wire=Impl::wire(h.stage.ptr);
    h.audio=h.decoding.load(std::memory_order_relaxed);
    input=h.decision=h.policy.plan(h.feedback,h.audio);
    if (h.forced_cap>=0) input.cap=h.decision.cap=h.forced_cap;
    wire->mask=256;
    wire->read=-1;
}


void Experts::resize_team(unsigned active, bool prefill) {
    // Large prompt groups share unpacked weights across rows. Only the
    // unshared lane can use the wider team. The first Backbone decode
    // step restores the decode cap, when work is bandwidth bound again.
    auto& team=impl_->team;
    team.resize(impl_->cpu ? team.settings().participants(
        std::thread::hardware_concurrency(),active,prefill) : 1);
}

int Experts::borrow(const KvLease::Pages& pages,int limit,int position,std::ostream* trace) {
    auto& h=*impl_;
    if (!h.frozen) return 0;
    auto& l=*h.lease;
    constexpr size_t projection=expert_projection(false);
    static_assert(KvLease::rows*KvLease::width*sizeof(float)==3*projection);
    if (!l.limit) {
        l.limit=limit;
        std::vector<int> ids;
        auto score=[&](int key) {
            auto& b=h.banks[key/256];
            return double(b.age[key%256])/std::max(1.,double(b.warm_calls));
        };
        for (int key=0;key<40*256;++key) {
            int slot=h.banks[key/256].slot[key%256];
            l.table[key]=slot<0 ? -1 : h.offsets[key/256]+slot;
            if (slot<0 && score(key)>0) ids.push_back(key);
        }
        auto n=std::min(int(ids.size()),limit/KvLease::rows*KvLease::banks);
        std::partial_sort(ids.begin(),ids.begin()+n,ids.end(),[&](int a,int b) {
            return score(a)==score(b) ? a<b : score(a)>score(b);
        });
        for (int i=0;i<n;++i) {
            int start=limit-(i/KvLease::banks+1)*KvLease::rows;
            auto ptr=pages[i%KvLease::banks]+start*KvLease::width;
            l.ranked.push_back({ids[i],reinterpret_cast<Byte*>(ptr)});
        }
    }
    // Prefill uses only the original bank. It may have overwritten both
    // directory scratch and old pages below the new prompt high-water mark.
    std::vector<const Byte*> pointers;
    for (auto& row:l.ranked) pointers.push_back(row.address);
    if (!pointers.empty()) check(cudaMemcpyAsync(h.directory(),pointers.data(),
        pointers.size()*sizeof(Byte*),cudaMemcpyHostToDevice,h.stream));
    return release(position,trace);
}

int Experts::release(int position,std::ostream* trace) {
    auto& h=*impl_;
    auto& l=*h.lease;
    auto start=Clock::now();
    int old=l.active;
    const auto projection=h.projection;
    l.resize(position,40*h.capacity,[&](const KvLease::Entry& row) {
        const auto& b=h.banks[row.key/256];
        for (int p=0;p<3;++p)
            check(cudaMemcpyAsync(row.address+p*projection,b.weights[p]+(row.key%256)*projection,
                                  projection,cudaMemcpyHostToDevice,h.stream));
    });
    check(cudaMemcpyAsync(h.routes.get(),l.table.data(),sizeof(l.table),cudaMemcpyHostToDevice,h.stream));
    check(cudaStreamSynchronize(h.stream));
    if (trace) {
        *trace<<"kv_lease "<<position<<" active="<<l.active<<" old="<<old
              <<" next="<<l.deadline()<<" update_ms="<<lap(start)<<" keys=";
        for (int i=0;i<l.active;++i) *trace<<(i ? "," : "")<<l.ranked[i].key;
        *trace<<'\n';
    }
    return l.deadline();
}

void Experts::freeze_hot() { impl_->freeze(); }

void Experts::batch(int layer, int count, const float* inputs, const int* ids,
                    const float* probs, float* residuals,const float* device_inputs,Timing* timing) {
    if (layer<0 || layer>=40 || count<0 || count>int(max_pairs/8)) throw std::out_of_range("expert batch");
    for (size_t j=0; j<size_t(count)*8; ++j)
        if (ids[j]<0 || ids[j]>=256) throw std::out_of_range("expert index");
    if (layer>=impl_->cpu || FD3_HOST_Q3_PERCENT) {
        for (int i=0;i<count;++i)
            add(layer,inputs+i*2048,ids+i*8,probs+i*8,residuals+i*2048);
        return;
    }
    if (count && impl_->frozen && device_inputs)
        return impl_->prompt(layer,count,inputs,ids,probs,residuals,device_inputs,timing);
    auto t=timing ? Clock::now() : Clock::time_point{};
    if (count) impl_->host_batch.run(impl_->team,impl_->view(layer,ids,count*8),count,inputs,ids,probs,residuals);
    if (timing) timing->host_ms+=lap(t);
}

void Experts::add(int layer, const float* input, const int* ids, const float* probs, float* residual,
                  cudaStream_t upstream,Timing* timing) {
    if (layer<0 || layer>=40) throw std::out_of_range("expert layer");
    for (int j=0; j<8; ++j)
        if (ids[j]<0 || ids[j]>=256) throw std::out_of_range("expert index");
    auto& b=impl_->banks[layer];
    ++b.calls;
    if (upstream && !impl_->hot && !FD3_HOST_Q3_PERCENT)
        return impl_->split(layer,input,ids,probs,residual,upstream,timing);
    if (upstream && !impl_->frozen) check(cudaStreamSynchronize(upstream));
    if (impl_->hot) {
        if (impl_->frozen) {
            if (!upstream) throw std::logic_error("resident decode requires a captured stream");
            Timing local;
            return impl_->split(layer,input,ids,probs,residual,upstream,
                                impl_->feedback && !timing ? &local : timing);
        }
        if (layer>=impl_->uploaded)
            for (int j=0; j<8; ++j) ++b.age[ids[j]];
        if (layer==39 && b.calls>=32 && impl_->uploaded<40) {
            impl_->stage_until(impl_->uploaded+1);
            // stage_until synchronized the final transfer. Finish this host
            // row unchanged and let prepare_segments capture on the next
            // step. Partial banks and adaptive dispatch keep their old gate.
            if (impl_->uploaded==40 && impl_->capacity==256 && !impl_->feedback &&
                !FD3_HOST_Q3_PERCENT
#ifdef FD3_SSD_LAB
                && !impl_->disk
#endif
            ) impl_->freeze();
        }
    }
    if (layer<impl_->cpu) {
        auto t=timing ? Clock::now() : Clock::time_point{};
        host(impl_->team,impl_->view(layer,ids,8,nullptr,0,true),b.packed.get(),input,ids,probs,residual);
        if (timing) timing->host_ms+=lap(t);
    }
    else impl_->execute(layer,input,ids,probs,residual);
}

void Experts::report(std::ostream& out) const {
#ifdef FD3_SSD_LAB
    if (impl_->disk) impl_->disk->report(out);
#endif
    const auto stride=impl_->stride;
    out<<"expert_format="<<(impl_->q8 ? "Q8_0" : "Q4_K")<<" bytes_per_expert="<<stride<<'\n';
    out<<"host_q3_percent="<<FD3_HOST_Q3_PERCENT<<" activation_bits="<<activation_report()<<'\n';
    if (impl_->hot)
        out<<"expert_hot frozen="<<impl_->frozen<<" uploaded="<<impl_->uploaded<<" freeze_ms="<<impl_->freeze_ms<<'\n';
    for (int i=0;i<40;++i) {
        auto& b=impl_->banks[i];
        out<<"expert layer="<<i<<" calls="<<b.calls;
        if (impl_->hot) {
            out<<" device=split slots="<<impl_->slots_in(i)<<" hits="<<b.hits
               <<" calibrated_calls="<<(impl_->frozen ? b.calls-b.warm_calls : 0)
               <<" prompt_hits="<<b.prompt_hits<<" prompt_pairs="<<b.prompt_pairs
               <<" split_calls="<<b.split_calls<<" upload_bytes="<<(i<impl_->uploaded ? impl_->slots_in(i)*stride : 0);
            if (impl_->frozen) {
                out<<" hot_ids=";
                for (int j=0; j<impl_->slots_in(i); ++j) out<<(j ? "," : "")<<b.resident[j];
            }
        } else if (i<impl_->cpu) out<<" device=cpu";
        else out<<" device=cuda slots="<<impl_->capacity<<" hits="<<b.hits
                <<" upload_bytes="<<(8*b.calls-b.hits)*stride;
        out<<'\n';
    }
}
} // namespace fd3
