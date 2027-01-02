#include "experts.hpp"
#include "expert_team.hpp"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <omp.h>
#include "expert_quant.hpp"
#include "expert_math.hpp"

namespace fd3 {
namespace {
using namespace expert_quant;
#ifdef FD3_HOST_A8
constexpr bool use_int8 = true;
#else
constexpr bool use_int8 = false;
#endif

constexpr int fraction = FD3_HOST_Q3_PERCENT;
static_assert(fraction == 0 || fraction == 50 || fraction == 100);

// The odd-ID split is a scheduling control, not an importance estimate.
// Resolve once per 64 rows. Never split the worker team by format.
template<class Fn>
inline void dispatch(HostWeights w, const Byte* packed, int id, Fn fn) {
    if constexpr (fraction != 0) {
        if (fraction == 100 || id%2) {
            auto p = packed + (fraction == 100 ? id : id/2)*3*q3_bytes;
            fn.template operator()<true>(p,p+q3_bytes,p+2*q3_bytes);
            return;
        }
    }
    if constexpr (fraction != 100) {
        fn.template operator()<false>(w.get(id,0),w.get(id,1),w.get(id,2));
    }
}

template<bool use_vnni, int blocks, bool three, bool q8>
inline float dot(const Byte* p, const Block<use_int8>* x) {
    if constexpr (q8) return q8_rows<blocks>(p,std::array{x})[0];
#if defined(__GNUC__) && __GNUC__ >= 12
    if constexpr (use_vnni) return vnni<blocks,use_int8,three>(p,x);
#endif
    return avx2<blocks,use_int8,three>(p,x);
}

template<bool use_vnni, int blocks, bool q8, size_t rows>
inline auto prompt_dot(const Byte* p, const std::array<const Block<use_int8>*,rows>& x) {
    if constexpr (q8) return q8_rows<blocks>(p,x);
#if defined(__GNUC__) && __GNUC__ >= 12
    if constexpr (use_vnni) return vnni_rows<blocks,use_int8>(p,x);
#endif
    return avx2_rows<blocks,use_int8>(p,x);
}

// Adjacent entries in an expert group always come from distinct tokens.
template<bool triples,class Input, class Apply>
inline void prompt_rows(const int* begin,const int* end,Input input,Apply apply) {
    const int* it=begin;
    // Keep one independent accumulator per row. Repeated Q4_K ranks
    // can share the same nibble and scale unpack across three inputs.
    if constexpr (triples)
        for (;end-it>=3;it+=3)
            apply(it,std::array{input(it[0]),input(it[1]),input(it[2])});
    for(;end-it>=2;it+=2)
        apply(it,std::array{input(it[0]),input(it[1])});
    if(it!=end) apply(it,std::array{input(it[0])});
}

// Fold ranks into the shared residual in router order, with one rounding
// per contribution. This applies even when every rank misses the cache.
template<class Lookup>
inline void fold(Lookup row, const float* probs, float* residual) {
    accumulate_ranks(row,probs,residual);
}

template<bool use_vnni,bool q8=false>
void run(ExpertTeam& team, HostWeights weights, const Byte* bank, const float* input, const int* ids,
         const float* probs, float* residual, unsigned mask=0, float* split=nullptr) {
    Block<use_int8> x[8], packed[8][2];
    for (int i=0; i<8; ++i) pack<q8>(x[i], input+i*256);
    alignas(64) float outputs[8*2048], mid[8][512];
    auto out = split ? split : outputs;
    int active[8], count=0;
    for (int i=0;i<8;++i) if (!(mask & (1u<<i))) active[count++]=i;
    // Constant tile sizes keep rank lookup out of integer division.
    constexpr int tile=32, chunks=512/tile;
    auto gate_tile=[&](int k) noexcept {
        int e=active[k/chunks], start=(k%chunks)*tile;
        dispatch(weights,bank,ids[e],[&]<bool q>(const Byte* gate,const Byte* up,const Byte*) {
            for (int j=start; j<start+tile; ++j) {
                size_t pos=j*8*(q ? 112 : expert_block<q8>);
                float g=dot<use_vnni,8,q,q8>(gate+pos,x);
                mid[e][j]=expert_activation(g,dot<use_vnni,8,q,q8>(up+pos,x));
            }
        });
    };
    auto pack_half=[&](int k) noexcept {
        int e=active[k/2];
        pack<q8>(packed[e][k%2],mid[e]+(k%2)*256);
    };
    if (team.settings().fuse_pack) {
        // Each half consumes exactly eight tiles. The last producer sees
        // all preceding writes through the counter's acquire/release chain.
        struct alignas(64) Half { std::atomic<int> done{0}; };
        Half halves[16];
        constexpr int tiles=chunks/2;
        team.run(count*chunks,[&](int k) noexcept {
            gate_tile(k);
            int half=k/tiles;
            if (halves[half].done.fetch_add(1,std::memory_order_acq_rel)==tiles-1)
                pack_half(half);
        });
    } else {
        team.run(count*chunks,gate_tile);
        team.run(count*2,pack_half);
    }
    team.run(count*16,[&](int k) noexcept {
        int e=active[k/16], start=k%16*128;
        dispatch(weights,bank,ids[e],[&]<bool q>(const Byte*,const Byte*,const Byte* down) {
            for (int j=start; j<start+128; ++j)
                out[e*2048+j]=dot<use_vnni,2,q,q8>(down+j*2*(q ? 112 : expert_block<q8>),packed[e]);
        });
    });
    if (split) return;
    fold([&](int k){ return outputs+k*2048; },probs,residual);
}
} // namespace

const char* Experts::activation_report() {
    return use_int8 ? "8" : "15";
}

std::unique_ptr<Byte[]> Experts::prepare(const Byte* const* w) {
    if constexpr (fraction == 0) return {};
    constexpr int count = fraction*256/100;
    auto data = std::make_unique_for_overwrite<Byte[]>(count*3*q3_bytes);
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int i=0; i<count*3; ++i) {
        int id = fraction == 100 ? i/3 : 2*(i/3)+1;
        repack(data.get()+i*q3_bytes,w[i%3]+id*blocks_per_matrix*144);
    }
    return data;
}

void Experts::host(ExpertTeam& team, HostWeights weights, const Byte* bank, const float* input,
                   const int* ids, const float* probs, float* residual) {
    if (weights.q8) return run<false,true>(team,weights,bank,input,ids,probs,residual);
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni"))
        return run<true>(team,weights,bank,input,ids,probs,residual);
#endif
    run<false>(team,weights,bank,input,ids,probs,residual);
}
void Experts::merge(const std::array<const float*,8>& rows,const float* probs,float* residual) {
    fold([&](int k){ return rows[k]; },probs,residual);
}
void Experts::host_split(ExpertTeam& team, HostWeights w,const float* x,const int* ids,unsigned mask,float* out) {
    if (w.q8) return run<false,true>(team,w,nullptr,x,ids,nullptr,nullptr,mask,out);
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni"))
        return run<true>(team,w,nullptr,x,ids,nullptr,nullptr,mask,out);
#endif
    run<false>(team,w,nullptr,x,ids,nullptr,nullptr,mask,out);
}

struct Experts::HostBatch::Buffers {
    Block<use_int8> x[3*max_prompt_pairs];
    float mid[512*max_prompt_pairs];
    float out[2048*max_prompt_pairs];
};

Experts::HostBatch::HostBatch() = default;
Experts::HostBatch::~HostBatch() = default;

// Group token/rank pairs by expert. Each weight tile stays hot across all
// its tokens. Scatter into rank order before doing the original reduction.
const float* Experts::HostBatch::run(ExpertTeam& team,HostWeights w,int n,const float* input,
                                     const int* ids,const float* probs,float* residual,const int* slots) {
    const int pairs=n*8;
    std::vector<int> order(pairs), boundaries{0};
    std::iota(order.begin(),order.end(),0);
    if (slots) std::erase_if(order,[&](int i){return slots[ids[i]]>=0;});
    if (order.empty()) return nullptr;
    std::sort(order.begin(),order.end(),[&](int a,int b){ return ids[a]<ids[b]; });
    for (size_t i=1;i<order.size();++i)
        if (ids[order[i]]!=ids[order[i-1]]) boundaries.push_back(i);
    const int groups=int(boundaries.size());
    boundaries.push_back(int(order.size()));
    if (!buffers) buffers=std::make_unique_for_overwrite<Buffers>();
    auto& [x,mid,out]=*buffers;
    auto packed=x+pairs;
    auto compute=[&]<bool v,bool q8=false>() {
        team.run(pairs,[&](int i) noexcept { pack<q8>(x[i],input+i*256); });
        // Smaller output stripes keep high fan-out experts from holding
        // the workers at the gate/up and down barriers.
        constexpr int stripe=q8 ? 64 : 32;
        constexpr int gates=512/stripe, downs=2048/stripe;
        team.run(groups*gates,[&](int k) noexcept {
            int a=boundaries[k/gates], b=boundaries[k/gates+1], start=k%gates*stripe;
            int id=ids[order[a]];
            for (int j=start;j<start+stripe;++j) {
                size_t p=j*8*expert_block<q8>;
                prompt_rows<!q8>(order.data()+a,order.data()+b,
                    [&](int r) -> const auto* { return x+(r/8)*8; },
                    [&](const int* rows,const auto& in) {
                        auto gate=prompt_dot<v,8,q8>(w.get(id,0)+p,in);
                        auto up=prompt_dot<v,8,q8>(w.get(id,1)+p,in);
                        for(size_t k=0;k<in.size();++k) {
                            float g=gate[k];
                            mid[rows[k]*512+j]=expert_activation(g,up[k]);
                        }
                    });
            }
        });
        team.run(int(order.size()),[&](int i) noexcept {
            int r=order[i];
            for(int j=0;j<2;++j) pack<q8>(packed[2*r+j],mid+r*512+j*256);
        });
        team.run(groups*downs,[&](int k) noexcept {
            int a=boundaries[k/downs], b=boundaries[k/downs+1], start=k%downs*stripe;
            auto down=w.get(ids[order[a]],2);
            for (int j=start;j<start+stripe;++j)
                prompt_rows<!q8>(order.data()+a,order.data()+b,
                    [&](int r) -> const auto* { return packed+r*2; },
                    [&](const int* rows,const auto& in) {
                        auto y=prompt_dot<v,2,q8>(down+j*2*expert_block<q8>,in);
                        for(size_t k=0;k<in.size();++k) out[rows[k]*2048+j]=y[k];
                    });
        });
        if (!slots) team.run(n,[&](int i) noexcept {
            fold([&](int k){ return out+(i*8+k)*2048; },probs+i*8,residual+i*2048);
        });
    };
    if (w.q8) compute.template operator()<false,true>();
    else
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni")) compute.template operator()<true>();
    else
#endif
        compute.template operator()<false>();
    return out;
}
} // namespace fd3
