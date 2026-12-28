#include "ssd_cache.hpp"
#include "ssd_reader.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <ostream>
#include <optional>
#include <set>
#include <tuple>
#include "ssd_trim.hpp"

namespace fd3 {
namespace {
using Clock=std::chrono::steady_clock;
using Byte=unsigned char;
constexpr int bytes=SsdReader::expert_bytes;
struct alignas(4096) Row { Byte data[bytes]; };
static_assert(sizeof(Row)==bytes);
int setting(const char* key,int fallback,int lo,int hi) {
    auto p=std::getenv(key);
    if (!p) return fallback;
    int v;
    auto end=p+std::strlen(p);
    auto parsed=std::from_chars(p,end,v);
    if (parsed.ec!=std::errc{} || parsed.ptr!=end || v<lo || v>hi)
        throw std::invalid_argument(key);
    return v;
}
double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
}

// Only one issuer per cache. No borrowed rows survive a call to acquire.
// Pinned demand rows leave the victim index until the whole tile is ready.
struct SsdCache::State {
    using Rank=std::tuple<double,uint64_t,int>;
    struct Entry { double score=-INFINITY; uint64_t stamp=0; Row* row=nullptr; };
    std::array<Entry,40*256> entries;
    std::array<const Tensor*,40> routers{};
    std::array<const Byte*,256> result{};
    std::set<Rank> victims, mapped_rows;
    int mapped_capacity=0;
    // Run the same admission policy on uncovered layers for pressure tests.
    // Their bytes are still sourced from the OS file cache, not direct I/O.
    bool hybrid=setting("FD3_SSD_HYBRID",0,0,1);
    std::array<std::array<const Byte*,3>,40> source{};
    bool verify_on_use=setting("FD3_SSD_VERIFY_ON_USE",0,0,1);
    std::array<bool,40*256> verified{};
    uint64_t verified_rows=0, copies=0;
    int depth=setting("FD3_SSD_QD",1,1,16);
    int half=setting("FD3_SSD_HALF",128,0,65536);
    int predict=setting("FD3_SSD_HINT",0,0,2);
    int capacity=setting("FD3_SSD_MIB",512,434,17282)*size_t(1<<20)/bytes;
    int used=0, layers=0, pending=-1;
    uint64_t tick=0, serial=0, demand=0, hits=0, reads=0, fallback=0;
    struct History { uint64_t attempts=0, matches=0; };
    History history[40][8]{};
    struct Cost { uint64_t probes=0, useful=0, pause=0; double spent=0; };
    Cost costs[40]{};
    int candidate=-1, rank_hint=0;
    uint64_t issued=0, correct=0, early=0, skipped=0;
    double copy_ms=0, load_ms=0, hint_ms=0, verify_ms=0;
    std::unique_ptr<Row[]> storage;
    Row* spare=nullptr;
    int mapped_policy=setting("FD3_SSD_MAPPED",0,0,3);
    uint64_t trims=0, logical_hits=0;
    double trim_ms=0;
    std::array<int,256> deferred{};
    int deferred_count=0;
    std::optional<SsdReader> io; // drains pending I/O before storage is destroyed

    std::unique_ptr<ExpertTrimQueue> trimmer;

    State(const Model& model,const std::filesystem::path& dir) {
#ifndef _WIN32
        if (verify_on_use) throw std::invalid_argument("on-use validation requires Windows read sharing");
#endif
        if (mapped_policy) {
            if (hybrid || (predict && dir.empty()))
                throw std::invalid_argument("mapped rows cannot be copied; hints require packed layers");
#ifndef _WIN32
            throw std::invalid_argument("mapped SSD mode requires Windows");
#else
            mapped_capacity=std::min(capacity,40*256);
            for (int l=0;l<40;++l) {
                auto name="model_weights/model.language_model.layers."+std::to_string(l)+".mlp.experts.";
                int p=0;
                for (auto part : {"gate","up","down"}) {
                    auto ptr=model[name+part+"_proj.weight"].data;
                    MEMORY_BASIC_INFORMATION info{};
                    if (!VirtualQuery(ptr,&info,sizeof(info)) || info.Type!=MEM_MAPPED)
                        throw std::invalid_argument("expected mapped GGUF expert weights");
                    source[l][p++]=ptr;
                }
            }
            if (mapped_policy==3)
                trimmer=std::make_unique<ExpertTrimQueue>([this](int k){ return trim(k); });
            if (dir.empty()) {
                capacity=0;
                return;
            }
#endif
        }
        io.emplace(dir,depth+1);
        if (!std::filesystem::is_regular_file(dir/"manifest.json"))
            throw std::invalid_argument("unpublished SSD pack");
        for (int l=0;l<40;++l) layers+=io->has(l);
        if (!layers) throw std::invalid_argument("empty SSD pack");
        if (mapped_policy) {
            // Share one payload budget. Direct reads need a spare and enough
            // rows for a worst-case prefill tile even on a small pack.
            // Bias scarce slots toward the more expensive tier without
            // increasing total row payload. Zero selects proportional allocation.
            int preferred=setting("FD3_SSD_DIRECT_ROWS",0,0,40*256);
            int direct=preferred ? preferred+1 : capacity*layers/40;
            direct=std::clamp(direct,257,std::min(capacity,layers*256+1));
            mapped_capacity=std::min(capacity-direct,(40-layers)*256);
            capacity=direct;
        }
        capacity=std::min(capacity-1,(hybrid ? 40 : layers)*256);
        require_host_memory(size_t(capacity+1)*bytes,"SSD expert cache");
        storage.reset(new Row[capacity+1]);
        spare=&storage[capacity];
        auto start=Clock::now();
        // The mapped GGUF remains authoritative, including for renamed packs.
        // By default validate the full pack before the first request.
        for (int l=0;l<40;++l) if (hybrid || io->has(l)) {
            auto name="model_weights/model.language_model.layers."+std::to_string(l)+".mlp.";
            routers[l]=&model[name+"gate.weight"];
            auto& planes=source[l];
            planes={model[name+"experts.gate_proj.weight"].data,
                                  model[name+"experts.up_proj.weight"].data,
                                  model[name+"experts.down_proj.weight"].data};
            if (!io->has(l) || verify_on_use) continue;
            for (int e=0;e<256;++e) {
                io->submit(0,l,e,spare->data);
                io->wait(0);
                verify(l*256+e,*spare);
            }
        }
        verify_ms=ms(start);
    }

    // The reader holds read-only handles for the cache lifetime. Never
    // publish an unverified demand row, including promoted predictions.
    void verify(int k,const Row& row) {
        for (int p=0;p<3;++p)
            if (std::memcmp(row.data+p*(bytes/3),source[k/256][p]+(k%256)*(bytes/3),bytes/3))
                throw std::runtime_error("SSD expert differs from mapped model");
        verified[k]=true;
        ++verified_rows;
    }

    std::array<bool,40*256> on_device{};
    Rank rank(int k) const {
        return {on_device[k] ? -INFINITY : entries[k].score,entries[k].stamp,k};
    }
    bool trim(int k) noexcept {
#ifdef _WIN32
        for (auto plane:source[k/256]) {
            auto addr=reinterpret_cast<uintptr_t>(plane+(k%256)*(bytes/3));
            // Do not touch partial boundary pages shared with neighbours.
            auto first=(addr+4095)&~uintptr_t(4095);
            auto last=(addr+bytes/3)&~uintptr_t(4095);
            if (!VirtualUnlock(reinterpret_cast<void*>(first),last-first)
                && GetLastError()!=ERROR_NOT_LOCKED)
                return false;
        }
        ++trims;
#endif
        return true;
    }
    // The index models reuse. Windows may evict an indexed row independently.
    // A low-ranked row can be rejected immediately, but trim it only after
    // all CPU consumers of the current tile have finished.
    void mapped_tile(const int* keys,int n,int layer,const bool* seen) {
        auto start=Clock::now();
        int m=0;
        for (int i=0;i<deferred_count;++i) {
            int k=deferred[i];
            if (mapped_rows.contains(rank(k)) || (layer==k/256 && seen[k%256])) continue;
            deferred[m++]=k;
        }
        if (trimmer) trimmer->submit(keys,n,deferred.data(),m);
        else if (mapped_policy==2)
            for (int i=0;i<m;++i)
                if (!trim(deferred[i])) throw std::runtime_error("cannot trim mapped expert");
        deferred_count=0;
        for (int i=0;i<n;++i) {
            int k=keys[i];
            logical_hits+=mapped_rows.erase(rank(k));
            touch(entries[k]);
            mapped_rows.insert(rank(k));
            if (mapped_rows.size()>size_t(mapped_capacity)) {
                auto first=mapped_rows.begin();
                deferred[deferred_count++]=std::get<2>(*first);
                mapped_rows.erase(first);
            }
        }
        fallback+=n;
        trim_ms+=ms(start);
    }
    void touch(Entry& e) {
        double t=half ? double(tick)/half : 0;
        e.score=half ? std::max(t,e.score)+std::log2(1+std::exp2(-std::abs(t-e.score))) : 0;
        e.stamp=++serial;
    }
    Row* claim() {
        if (used<capacity) return &storage[used++];
        auto first=victims.begin();
        if (first==victims.end()) throw std::logic_error("SSD tile exceeds cache");
        auto& e=entries[std::get<2>(*first)];
        victims.erase(first);
        auto ptr=e.row;
        e.row=nullptr;
        return ptr;
    }
    const Byte* const* fetch(int l,const int* ids,int count,const int* slots,unsigned mask,bool decode) {
        if (decode && !l) ++tick;
        if (pending>=0 && (!decode || pending/256!=l)) {
            io->cancel(depth);
            pending=-1;
        }
        std::array<int,256> keys{}, missing{};
        int n=0,m=0;
        bool seen[256]{};
        for (int j=0;j<count;++j) {
            int id=ids[j];
            if ((j<8 && (mask&(1u<<j))) || (slots && slots[id]>=0) || seen[id]) continue;
            seen[id]=true;
            keys[n++]=l*256+id;
        }
        if (candidate>=0) {
            if (decode && candidate/256==l) {
                auto& h=history[l][rank_hint];
                ++h.attempts;
                h.matches+=seen[candidate%256];
            }
            candidate=-1;
        }
        if (mapped_policy && (!io || !io->has(l))) {
            mapped_tile(keys.data(),n,l,seen);
            return nullptr;
        }
        if (!hybrid && !io->has(l)) {
            fallback+=n;
            return nullptr;
        }
        auto start=Clock::now();
        demand+=n;
        for (int i=0;i<n;++i) {
            auto k=keys[i];
            auto& e=entries[k];
            if (e.row) {
                victims.erase(rank(k));
                ++hits;
            } else missing[m++]=k;
            touch(e);
        }
        if (pending>=0) {
            if (seen[pending%256]) {
                early+=io->ready(depth);
                io->wait(depth);
                entries[pending].row=spare;
                spare=claim();
                ++correct;
                ++costs[l].useful;
            } else io->cancel(depth);
            pending=-1;
        }
        int queued=0;
        for (int i=0;i<m;++i) {
            int k=missing[i];
            auto& e=entries[k];
            if (e.row) continue;
            e.row=claim();
            if (!io->has(l)) {
                for (int p=0;p<3;++p)
                    std::memcpy(e.row->data+p*(bytes/3),source[l][p]+(k%256)*(bytes/3),bytes/3);
                ++copies;
                continue;
            }
            io->submit(queued++,l,k%256,e.row->data);
            ++reads;
            if (queued==depth) {
                for (int j=0;j<queued;++j) io->wait(j);
                queued=0;
            }
        }
        for (int j=0;j<queued;++j) io->wait(j);
        for (int i=0;i<n;++i) {
            int k=keys[i];
            if (verify_on_use && !verified[k] && io->has(l)) {
                auto check=Clock::now();
                verify(k,*entries[k].row);
                verify_ms+=ms(check);
            }
            result[k%256]=entries[k].row->data;
            victims.insert(rank(k));
        }
        (io->has(l) ? load_ms : copy_ms)+=ms(start);
        return result.data();
    }
};

SsdCache::SsdCache(std::unique_ptr<State> s):state(std::move(s)) {}
SsdCache::~SsdCache()=default;
std::unique_ptr<SsdCache> SsdCache::open(const Model& model,bool supported) {
    const char* dir=std::getenv("FD3_SSD_DIR");
    if (!dir) dir="";
    if (!*dir && !setting("FD3_SSD_MAPPED",0,0,3)) return {};
    if (!supported) throw std::invalid_argument("SSD experiment requires automatic Q4_K placement without feedback");
    return std::unique_ptr<SsdCache>(new SsdCache(std::make_unique<State>(model,std::filesystem::u8path(dir))));
}
const Byte* const* SsdCache::acquire(int l,const int* ids,int n,const int* slots,unsigned mask,bool decode) {
    if (!state) throw std::runtime_error("SSD session failed");
    try { return state->fetch(l,ids,n,slots,mask,decode); }
    catch (...) { state.reset(); throw; }
}

// Frozen device experts may still be read by unsplit ICL prefill.
// Keep their data eligible for demand, but evict duplicate mappings first.
void SsdCache::device_residency(const int* slots) {
    if (!state || !state->mapped_policy || !setting("FD3_SSD_EXCLUSIVE",0,0,1)) return;
    auto& s=*state;
    for (int k=0;k<40*256;++k) {
        if (slots[k]<0 || (s.io && s.io->has(k/256))) continue;
        bool resident=s.mapped_rows.erase(s.rank(k))!=0;
        s.on_device[k]=true;
        if (resident) s.mapped_rows.insert(s.rank(k));
    }
}

// Approximate the next router from the current real MoE input. The
// resulting ID can only start a read; demand alone admits a row.
void SsdCache::hint(int layer,const float* input,const int* resident) {
    auto& s=*state;
    if (!s.predict || !s.io->has(layer) || s.pending>=0) return;
    auto& cost=s.costs[layer];
    // Even a useful read can hide at most one demand wait. If the
    // optimistic saving cannot pay for probing, sample less often.
    if (s.predict==2 && cost.probes>=16) {
        if (cost.spent>cost.useful*s.load_ms/std::max<uint64_t>(1,s.reads))
            cost.pause=64;
        cost.probes=cost.useful=0;
        cost.spent=0;
    }
    if (s.predict==2 && cost.pause) {
        --cost.pause;
        return;
    }
    auto start=Clock::now();
    auto logits=s.routers[layer]->mul(Vec(input,input+2048));
    std::array<int,256> ids;
    std::iota(ids.begin(),ids.end(),0);
    std::partial_sort(ids.begin(),ids.begin()+8,ids.end(),
        [&](int a,int b){ return logits[a]>logits[b]; });
    for (int r=0;r<8;++r) {
        int id=ids[r], k=layer*256+id;
        if (resident[id]>=0 || s.entries[k].row) continue;
        s.candidate=k;
        s.rank_hint=r;
        // Continue scoring skipped predictions so a layer can recover.
        auto h=s.history[layer][r];
        if (s.predict==2 && h.attempts>=2 && h.matches*2<h.attempts) ++s.skipped;
        else {
            s.io->submit(s.depth,layer,id,s.spare->data);
            s.pending=k;
            ++s.issued;
        }
        break;
    }
    double elapsed=ms(start);
    s.hint_ms+=elapsed;
    cost.spent+=elapsed;
    if (s.predict==2) ++cost.probes;
}
void SsdCache::report(std::ostream& out) const {
    if (!state) return;
    const auto& s=*state;
    if (s.trimmer) {
        auto start=Clock::now();
        auto& t=*s.trimmer;
        t.flush();
        out<<"trim_queue peak="<<t.peak<<" dropped="<<t.dropped<<" stale="<<t.stale
           <<" errors="<<t.errors<<" drain_ms="<<ms(start)<<'\n';
    }
    out<<"ssd layers="<<s.layers<<" slots="<<s.capacity<<" used="<<s.used<<" demand="<<s.demand
       <<" map_slots="<<s.mapped_capacity<<" map_used="<<s.mapped_rows.size()
       <<" policy="<<s.mapped_policy<<" logical_hits="<<s.logical_hits
       <<" trims="<<s.trims<<" trim_ms="<<s.trim_ms
       <<" hits="<<s.hits<<" reads="<<s.reads<<" mapped="<<s.fallback<<" load_ms="<<s.load_ms
       <<" copies="<<s.copies<<" copy_ms="<<s.copy_ms
       <<" verified="<<s.verified_rows<<" on_use="<<s.verify_on_use
       <<" verify_ms="<<s.verify_ms<<" hints="<<s.issued<<" correct="<<s.correct
       <<" skipped="<<s.skipped<<" early="<<s.early<<" hint_ms="<<s.hint_ms<<'\n';
}
}
