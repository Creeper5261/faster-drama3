#ifdef FD3_ROUTE_LAB
#include "precision.hpp"
#endif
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
inline void dispatch(const Byte* const* w, const Byte* packed, int id, Fn fn) {
    if constexpr (fraction != 0) {
        if (fraction == 100 || id%2) {
            auto p = packed + (fraction == 100 ? id : id/2)*3*q3_bytes;
            fn.template operator()<true>(p,p+q3_bytes,p+2*q3_bytes);
            return;
        }
    }
    if constexpr (fraction != 100) {
        size_t offset=id*blocks_per_matrix*144;
        fn.template operator()<false>(w[0]+offset,w[1]+offset,w[2]+offset);
    }
}

template<bool use_vnni, int blocks, bool three>
inline float dot(const Byte* p, const Block<use_int8>* x) {
#if defined(__GNUC__) && __GNUC__ >= 12
    if constexpr (use_vnni) return vnni<blocks,use_int8,three>(p,x);
#endif
    return avx2<blocks,use_int8,three>(p,x);
}

template<bool use_vnni, int blocks, size_t rows>
inline auto prompt_dot(const Byte* p, const std::array<const Block<use_int8>*,rows>& x) {
#if defined(__GNUC__) && __GNUC__ >= 12
    if constexpr (use_vnni) return vnni_rows<blocks,use_int8>(p,x);
#endif
    return avx2_rows<blocks,use_int8>(p,x);
}

// Adjacent entries in an expert group always come from distinct tokens.
template<class Input, class Apply>
inline void prompt_pairs(const int* begin,const int* end,Input input,Apply apply) {
    const int* it=begin;
    for(;end-it>=2;it+=2)
        apply(it,std::array{input(it[0]),input(it[1])});
    if(it!=end) apply(it,std::array{input(it[0])});
}

// Fold ranks into the shared residual in router order, with one rounding
// per contribution. This applies even when every rank misses the cache.
template<class Lookup>
inline void fold(Lookup row, const float* probs, float* residual) {
#ifdef FD3_ROUTE_LAB
    if (lab::math==lab::Math::native_fold) return lab::shared_last(row,probs,residual);
#endif
    for (int k=0; k<8; ++k) {
        const float* values=row(k);
        for (int j=0; j<2048; ++j)
            residual[j]=std::fma(probs[k],values[j],residual[j]);
    }
}

template<bool use_vnni>
void run(ExpertTeam& team, const Byte* const* weights, const Byte* bank, const float* input, const int* ids,
         const float* probs, float* residual, unsigned mask=0, float* split=nullptr) {
    Block<use_int8> x[8], packed[8][2];
    for (int i=0; i<8; ++i) pack(x[i], input+i*256);
    alignas(64) float outputs[8*2048], mid[8][512];
    auto out = split ? split : outputs;
    int active[8], count=0;
    for (int i=0;i<8;++i) if (!(mask & (1u<<i))) active[count++]=i;
    // Constant tile sizes keep rank lookup out of integer division.
    constexpr int tile=32, chunks=512/tile;
    team.run(count*chunks,[&](int k) noexcept {
        int e=active[k/chunks], start=(k%chunks)*tile;
        dispatch(weights,bank,ids[e],[&]<bool q>(const Byte* gate,const Byte* up,const Byte*) {
            for (int j=start; j<start+tile; ++j) {
                size_t pos=j*8*(q ? 112 : 144);
                float g=dot<use_vnni,8,q>(gate+pos,x);
                mid[e][j]=expert_activation(g,dot<use_vnni,8,q>(up+pos,x));
            }
        });
    });
    team.run(count*2,[&](int k) noexcept {
        int e=active[k/2];
        pack(packed[e][k%2],mid[e]+(k%2)*256);
    });
    team.run(count*16,[&](int k) noexcept {
        int e=active[k/16], start=k%16*128;
        dispatch(weights,bank,ids[e],[&]<bool q>(const Byte*,const Byte*,const Byte* down) {
            for (int j=start; j<start+128; ++j)
                out[e*2048+j]=dot<use_vnni,2,q>(down+j*2*(q ? 112 : 144),packed[e]);
        });
    });
    if (split) return;
    fold([&](int k){ return outputs+k*2048; },probs,residual);
}
} // namespace

const char* Experts::activation_report() {
#ifdef FD3_ROUTE_LAB
    switch(lab::math) {
        case lab::Math::native: break;
        case lab::Math::native_fold: return "15 reduction=fold";
        case lab::Math::both_fold: return "15 projection=float reduction=fold";
        case lab::Math::both_tree: return "15 projection=float reduction=tree";
        case lab::Math::both: return "15 projection=float";
        case lab::Math::input: return "15,32 projection=float";
        case lab::Math::middle: return "32,15 projection=float";
        case lab::Math::fp: return "32 projection=float";
        case lab::Math::tree: return "32 projection=float reduction=tree";
        case lab::Math::fold: return "32 projection=float reduction=fold";
    }
#endif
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

void Experts::host(ExpertTeam& team, const Byte* const* weights, const Byte* bank, const float* input,
                   const int* ids, const float* probs, float* residual) {
#ifdef FD3_ROUTE_LAB
    if (!lab::native_dot()) return lab::expert(team,weights,input,ids,probs,residual);
#endif
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni"))
        return run<true>(team,weights,bank,input,ids,probs,residual);
#endif
    run<false>(team,weights,bank,input,ids,probs,residual);
}
void Experts::merge(const std::array<const float*,8>& rows,const float* probs,float* residual) {
    fold([&](int k){ return rows[k]; },probs,residual);
}
void Experts::host_split(ExpertTeam& team, const Byte* const* w,const float* x,const int* ids,unsigned mask,float* out) {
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
const float* Experts::HostBatch::run(ExpertTeam& team,const Byte* const* w,int n,const float* input,
                                     const int* ids,const float* probs,float* residual,const int* slots) {
#ifdef FD3_ROUTE_LAB
    if (!lab::native_dot()) {
        if (slots) throw std::logic_error("FP32 diagnostics require no GPU experts");
        for(int i=0;i<n;++i)
            lab::expert(team,w,input+i*2048,ids+i*8,probs+i*8,residual+i*2048);
        return nullptr;
    }
#endif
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
    auto compute=[&]<bool v>() {
        team.run(pairs,[&](int i) noexcept { pack(x[i],input+i*256); });
        team.run(groups*8,[&](int k) noexcept {
            int a=boundaries[k/8], b=boundaries[k/8+1], start=k%8*64;
            size_t offset=ids[order[a]]*blocks_per_matrix*144;
            for (int j=start;j<start+64;++j) {
                size_t p=offset+j*8*144;
                prompt_pairs(order.data()+a,order.data()+b,
                    [&](int r) -> const auto* { return x+(r/8)*8; },
                    [&](const int* rows,const auto& in) {
                        auto gate=prompt_dot<v,8>(w[0]+p,in);
                        auto up=prompt_dot<v,8>(w[1]+p,in);
                        for(size_t k=0;k<in.size();++k) {
                            float g=gate[k];
                            mid[rows[k]*512+j]=expert_activation(g,up[k]);
                        }
                    });
            }
        });
        team.run(int(order.size()),[&](int i) noexcept {
            int r=order[i];
            for(int j=0;j<2;++j) pack(packed[2*r+j],mid+r*512+j*256);
        });
        team.run(groups*32,[&](int k) noexcept {
            int a=boundaries[k/32], b=boundaries[k/32+1], start=k%32*64;
            auto down=w[2]+ids[order[a]]*blocks_per_matrix*144;
            for (int j=start;j<start+64;++j)
                prompt_pairs(order.data()+a,order.data()+b,
                    [&](int r) -> const auto* { return packed+r*2; },
                    [&](const int* rows,const auto& in) {
                        auto y=prompt_dot<v,2>(down+j*2*144,in);
                        for(size_t k=0;k<in.size();++k) out[rows[k]*2048+j]=y[k];
                    });
        });
        if (!slots) team.run(n,[&](int i) noexcept {
            fold([&](int k){ return out+(i*8+k)*2048; },probs+i*8,residual+i*2048);
        });
    };
#if defined(__GNUC__) && __GNUC__ >= 12
    if (__builtin_cpu_supports("avxvnni")) compute.template operator()<true>();
    else
#endif
        compute.template operator()<false>();
    return out;
}
} // namespace fd3
