#include "numeric_trace.hpp"
#include "session.hpp"
#include "prefix_cache.hpp"
#include "playback.hpp"
#include "../include/fd3.h"
#include "serial_worker.hpp"
#include <optional>
#include "backbone.hpp"
#include "dac.hpp"
#include "speech.hpp"
#ifdef FD3_CUDA
#include "hybrid.hpp"
#include "tokenizer.hpp"
#include "cuda_backbone.hpp"
#include "cuda_speech.hpp"
#include "cuda_dac.hpp"
#include "cuda_reference.hpp"
#include <cstdlib>
#include <cstdio>
#include <string_view>
#include "experts.hpp"
#include "placement.hpp"
#include <cuda_runtime_api.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#ifdef __linux__
#include <sys/utsname.h>
#include <string_view>
#endif
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace fd3 {
namespace {
#ifdef FD3_CUDA
// Look up only an explicitly prepared checkpoint. A miss leaves the
// original, larger expert batch intact and makes no new reservation.
size_t restore_instruction(PrefixCache& cache, PrefixFormat format, const Request& r,
                           CudaBackbone& backbone, CudaSpeech& speech) {
    if (r.audio.empty() || !format.batched) return 0;
    const auto ids=std::span<const int>(r.prompt).first(r.prefix_rows);
    const auto n=Tokenizer::header_rows(ids);
    // The Tower also consumes the next row's acoustic label.
    if (!n || std::any_of(r.audio.begin(),r.audio.begin()+n+1,
                          [](const Codes& c) { return c[0]>=0; })) return 0;
    format.instruction=true;
    return cache.restore({format,ids.first(n),{}},[&](std::span<const float> host) {
        size_t split=backbone.prefix_floats(n);
        backbone.restore_prefix(n,host.first(split));
        speech.restore_prefix(n,host.subspan(split));
    },false,false) ? n : 0;
}
#endif

void validate(const Request& r) {
    // Reject malformed requests before mutating a shared decoder.
    r.sampling.resolved();
    if (!r.audio.empty()) {
        if (r.audio.size()!=r.prompt.size() || !r.prefix_rows || r.prefix_rows>=r.prompt.size())
            throw std::invalid_argument("invalid audio prompt shape");
        for (size_t i=0; i<r.audio.size(); ++i) {
            const auto& c=r.audio[i];
            const bool semantic=r.prompt[i]>=248099 && r.prompt[i]<248099+4096;
            if (!semantic && c[0]==-1) continue;
            if (!semantic || i>=r.prefix_rows || c[0]!=r.prompt[i]-248099 ||
                std::any_of(c.begin(),c.end(),[](int n) { return n<0 || n>=4096; }))
                throw std::invalid_argument("invalid audio prompt row");
        }
    }
    if (r.prompt.empty() || r.prompt.size()>8192 || !r.max_frames || r.max_frames>4096)
        throw std::invalid_argument("expected 1..8192 prompt rows and 1..4096 generated frames");
}
template<class B, class T, class D>
Finish stream(const Model& model, const Request& request, const Sink& sink, std::ostream* trace,
              B& backbone, T& speech, D& dac, bool early_chunks=false,
              uint32_t flags=0, PrefixCache* cache=nullptr, PrefixFormat format={}) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now()-start).count(); };
    auto& ids = request.prompt;

    if (trace) {
        *trace << std::setprecision(9) << "request " << request.seed << ' ' << request.max_frames;
        const auto& s = request.sampling;
        *trace << ' ' << static_cast<int>(s.mode) << ' ' << s.temperature << ' ' << s.top_k
               << ' ' << s.top_p << ' ' << s.epsilon << "\nprompt";
        for (auto id : ids) *trace << ' ' << id;
        *trace << '\n';
        for (size_t i=0;i<request.audio.size();++i) if (request.audio[i][0]>=0) {
            *trace << "ref " << i;
            for (auto c : request.audio[i]) *trace << ' ' << c;
            *trace << '\n';
        }
    }

    const auto& tokens = model["model.language_model.embed_tokens.weight"];
    std::span<const Codes> conditioning=request.audio;
    auto embedding=[&](size_t i) {
        if (!conditioning.empty() && conditioning[i][0]>=0) return speech.feedback(conditioning[i]);
        return tokens.row(ids[i]);
    };
    auto labels=[&](size_t i,size_t n) {
        return conditioning.empty() ? conditioning : conditioning.subspan(i,n+1);
    };
    Vec hidden;
    size_t begin=0;
#ifdef FD3_CUDA
    if constexpr (std::is_same_v<B,CudaBackbone>) {
        auto consume=[&](size_t end) {
            if (flags & FD3_BATCH_PREFILL) {
                std::vector<Vec> rows;
                const size_t start=begin;
                for (;begin<end;++begin) rows.push_back(embedding(begin));
                auto states=backbone.prefill(rows,end==ids.size());
                const size_t count=states.size()-(end==ids.size());
                speech.prefill_batch(std::span<const Vec>(states).first(count),labels(start,count));
                hidden=std::move(states.back());
            } else {
                for (;begin<end;++begin) {
                    hidden=backbone.step(embedding(begin));
                    if (begin+1<ids.size()) speech.prefill(hidden,labels(begin,1));
                }
            }
        };
        // The next row after the saved user header is always text. No
        // target code or sampling history enters the checkpoint. Use the
        // same batch boundary on a cache miss and with caching disabled.
        const size_t envelope=request.prefix_rows;
        const size_t n=ids.size();
        const bool remember=cache && (flags & FD3_CACHE_TEXT) && conditioning.empty() && n>1;
        auto full=format;
        full.complete_text=true;
        PrefixKey text_key{full,ids,{}};
        const size_t split_text=remember ? backbone.prefix_floats(n) : 0;
        const size_t tower=remember ? speech.prefix_floats(n-1) : 0;
        // The last hidden row has not entered the Tower yet. Save that
        // row alongside the two different history lengths, before sampling.
        bool hit=remember && cache->restore(text_key,[&](std::span<const float> host) {
            backbone.restore_prefix(n,host.first(split_text));
            speech.restore_prefix(n-1,host.subspan(split_text,tower));
            hidden.assign(host.begin()+split_text+tower,host.end());
        });
        if (hit) begin=n;
        else if (envelope && n>envelope) {
            PrefixKey key{format,std::span<const int>(ids).first(envelope),
                          conditioning.empty()?conditioning:conditioning.first(envelope)};
            const size_t split=backbone.prefix_floats(envelope);
            if (!cache) consume(envelope);
            else {
                hit=cache->share(key,split+speech.prefix_floats(envelope),
                    [&](std::span<const float> host) {
                        backbone.restore_prefix(envelope,host.first(split));
                        speech.restore_prefix(envelope,host.subspan(split));
                    },
                    [&] {
                        begin=restore_instruction(*cache,format,request,backbone,speech);
                        if (trace && begin) *trace<<"icl_header reused="<<begin<<'\n';
                        consume(envelope);
                    },
                    [&](std::span<float> host) {
                        backbone.save_prefix(host.first(split));
                        speech.save_prefix(host.subspan(split));
                    });
                if (hit) begin=envelope;
            }
        }
        if (trace) *trace<<"schedule "<<flags<<" reused "<<(hit?begin:0)<<" prefix_s "<<elapsed()<<'\n';
        if (begin<n) {
            consume(n);
            if (remember) cache->save(text_key,split_text+tower+hidden.size(),[&](std::span<float> host) {
                backbone.save_prefix(host.first(split_text));
                speech.save_prefix(host.subspan(split_text,tower));
                std::copy(hidden.begin(),hidden.end(),host.begin()+split_text+tower);
            });
        }
        if (flags & FD3_KV_LEASE) backbone.lease(speech.kv_pages());
    }
#endif
    for (size_t i = begin; i < ids.size(); ++i) {
        hidden = backbone.step(embedding(i));
        if (i+1 < ids.size()) speech.prefill(hidden,labels(i,1));
    }
    if (trace) {
        *trace << "prefill " << ids.size() << ' ' << hidden.size() << ' ' << elapsed() << "\nhidden";
        for (float z : hidden) *trace << ' ' << z;
        *trace << std::endl;
    }
    std::vector<Codes> pending;
    using Packet=std::pair<std::vector<int16_t>,double>;
    std::future<Packet> decoding;
    Playback playback;
    size_t inflight=0;
    auto decode = [&](const std::vector<Codes>& rows) {
        auto before = elapsed();
        // A completed future can remain valid until the next delivery.
        // Observe the actual decoder interval including its stream fence.
#ifdef FD3_CUDA
        if constexpr (std::is_same_v<B,CudaBackbone>)
            if (flags & (FD3_BALANCE|FD3_OBSERVE|FD3_GUARD_L2)) backbone.dac_active(true);
#endif
        auto pcm = dac.decode(rows);
#ifdef FD3_CUDA
        if constexpr (std::is_same_v<B,CudaBackbone>)
            if (flags & (FD3_BALANCE|FD3_OBSERVE|FD3_GUARD_L2)) backbone.dac_active(false);
#endif
        std::vector<int16_t> data(pcm.size());
        for (size_t i = 0; i < pcm.size(); ++i) {
            if (!std::isfinite(pcm[i])) throw std::runtime_error("nonfinite PCM");
            data[i] = static_cast<int16_t>(std::lround(std::clamp(pcm[i], -1.f, 1.f)*32767));
        }
        return Packet{std::move(data),elapsed()-before};
    };
    std::optional<SerialWorker> audio,books;
    int device=0;
#ifdef FD3_CUDA
    if (flags & (FD3_PIPELINE|FD3_ASYNC_DAC)) {
        if (cudaGetDevice(&device)!=cudaSuccess) throw std::runtime_error("CUDA device unavailable");
        if (flags & FD3_ASYNC_DAC) audio.emplace();
        if (flags & FD3_PIPELINE) books.emplace();
    }
#endif
    auto bind=[device] {
#ifdef FD3_CUDA
        if (cudaSetDevice(device)!=cudaSuccess) throw std::runtime_error("CUDA worker device unavailable");
#endif
    };
    auto deliver = [&](Packet packet) {
        auto& [data,seconds]=packet;
        if (trace) *trace << "dac_s " << seconds << '\n';
        if (trace) *trace << "pcm " << data.size() << ' ' << elapsed() << std::endl;
        if (flags & FD3_PLAYBACK) {
            playback.deliver(1000*elapsed(),data.size());
            inflight=0;
        }
        return sink(data);
    };
    auto drain = [&]{ return !decoding.valid() || deliver(decoding.get()); };
    auto emit = [&](bool overlap) {
        if (!drain()) return false;
        if (pending.empty()) return true;
        if (overlap && (flags & FD3_ASYNC_DAC)) {
            inflight=pending.size();
            decoding=audio->submit([decode,bind,rows=std::move(pending)] {
                bind();
                return decode(rows);
            });
            pending.clear();
            return true;
        }
        auto packet=decode(pending);
        pending.clear();
        return deliver(std::move(packet));
    };
#ifdef FD3_CUDA
    // Prefix waiters and prefill are not ready to contribute decode rows.
    std::optional<CudaBackbone::Activity> decoding_lane;
    if constexpr (std::is_same_v<B,CudaBackbone>)
        decoding_lane.emplace(backbone.decoder_count());
#endif
    Codes last{};
    bool advanced=false;
    Finish finish = Finish::limit;
    for (size_t i = 0; i < request.max_frames; ++i) {
        double before=elapsed();
        if (i && !advanced) hidden = backbone.step(speech.feedback(last));
        double middle=elapsed();
        double overlap=0;
        std::optional<Codes> frame;
#ifdef FD3_CUDA
        if constexpr (std::is_same_v<B,CudaBackbone>) {
#ifdef FD3_NUMERIC_TRACE
            if (trace) numeric_row(*trace, "final", i, 0, hidden);
#endif
            // First PCM takes priority. Only C0 and C1 feed the next backbone
            // position. Finish the other books before touching the sampler again.
            advanced=(flags & FD3_PIPELINE) && i>2 && i+1<request.max_frames;
            if (advanced) {
                    frame=speech.begin_frame(hidden);
                if (frame) {
                    auto next=speech.feedback(*frame);
                    auto tail=books->submit([&speech,bind]{ bind(); return speech.finish_frame(); });
                    auto t=elapsed();
                        hidden=backbone.step(std::move(next));
                    overlap+=elapsed()-t;
                        frame=tail.get();
                    if (trace) *trace<<"pipeline "<<i<<" c01_s="<<t-middle<<" backbone_s="<<overlap
                                     <<" tail_wait_s="<<elapsed()-t-overlap<<'\n';
                }
            } else frame=speech.sample(hidden);
            if (trace) speech.sampler().flush(*trace,i);
#ifdef FD3_NUMERIC_TRACE
            if (trace) speech.dump_numeric(*trace, i);
#endif
        } else
#endif
        frame=speech.sample(hidden);
        if (trace) *trace << "step_s " << i << ' ' << middle-before+overlap << ' ' << elapsed()-middle-overlap << '\n';
        if (decoding.valid() && decoding.wait_for(std::chrono::seconds(0))==std::future_status::ready &&
            !drain()) return Finish::cancelled;
        if (!frame) {
            finish = Finish::eos;
            break;
        }
        if (trace) {
            *trace << "frame " << i;
            for (auto c : *frame) *trace << ' ' << c;
            *trace << ' ' << elapsed() << std::endl;
        }
        last = *frame;
        if (request.capture) request.capture->push_back(last);
        pending.push_back(last);
        // Build playback credit gradually before switching to full DAC blocks.
        size_t chunk = early_chunks && i<=32 ? 4 : 8;
        // At near-realtime speed a 4 -> 8 step on frame 33 can exhaust
        // the player's buffer. Keep packet sizes deterministic on replay.
        if (flags & FD3_PACED_PACKETS) chunk=i<=8 ? 1 : i<=32 ? 2 : i<=80 ? 4 : 8;
        else if (flags & FD3_SHORT_PACKETS) chunk=i<=8 ? 1 : i<=16 ? 2 : chunk;
        if (flags & FD3_PLAYBACK) {
            double now=1000*elapsed();
            chunk=playback.target(now,pending.size(),inflight);
            if (trace) *trace<<"playback "<<i<<" credit_ms="<<playback.credit(now)
                             <<" pending="<<pending.size()<<" inflight="<<inflight<<" target="<<chunk<<'\n';
        }
        if ((i == 0 || pending.size() >= chunk) && !emit(i>((flags & FD3_SHORT_PACKETS)?5:0))) return Finish::cancelled;
    }
    return emit(false) ? finish : Finish::cancelled;
}
} // namespace

Finish generate(const Model& m, const Request& r, const Sink& sink, std::ostream* trace) {
    validate(r);
    Backbone b(m,trace);
    Speech s(m,r.seed,r.sampling,r.prompt);
    Dac d(m);
    return stream(m,r,sink,trace,b,s,d);
}

#ifdef FD3_CUDA
namespace {
constexpr size_t unit=1u<<20, margin=384*unit;
size_t rounded(size_t n) { return (n+127)/128*128; }
size_t driver_allowance() {
#ifdef __linux__
    // The same Linux binary can run under WSL (WDDM) or a native driver.
    // On native Linux the CUDA context added ~194 MiB beyond the WDDM
    // estimate at every residency level. Round the extra up in 64 MiB steps.
    utsname os{};
    if (uname(&os)!=0) return 384*unit;
    const std::string_view release(os.release);
    if (release.find("microsoft")==release.npos && release.find("Microsoft")==release.npos)
        return 384*unit;
#endif
    return 128*unit;
}
size_t fixed_bytes(const Model& model,size_t n,bool compact) {
    // Include context and allocator overhead once per physical model.
    return driver_allowance()+CudaBackbone::budget(model,n)+CudaSpeech::budget(model,n,compact)+
           CudaDac::budget(model,n);
}
size_t session_bytes(size_t n) {
    // 30 recurrent matrices, DAC history and workspace, graph headroom,
    // 10 Backbone and 13 Tower attention caches with 1024 floats per row.
    // Each extra prompt row needs the dense projection and attention
    // scratch, two device exchanges, and workspace for eight ranks. The
    // original lane allowance covers 32 rows. Round the excess up.
    constexpr size_t extra=Experts::prompt_limit-32;
    constexpr size_t words=16448+2*(2048*2+256+1)+8*Experts::group_words;
    size_t prompt=extra*(words+std::max<size_t>(512,n*16))*sizeof(float);
    return 160*unit+n*23*1024*sizeof(float)+((prompt+unit-1)/unit)*unit;
}
size_t headroom(size_t& available) {
    size_t total;
    auto status=cudaMemGetInfo(&available,&total);
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return available>margin?available-margin:0;
}
} // namespace
struct Hybrid::State {
    // One reservation for immutable parameters. The counter includes the
    // owner and is released only after all of a lane's buffers are freed.
    std::shared_ptr<std::mutex> group;
    size_t reservation;
    size_t capacity;
    CudaBackbone backbone;
    CudaSpeech speech;
    CudaDac dac;
    State(const Model& m,size_t n,int cpu,int slots,bool compact,uint32_t flags,size_t bytes)
        : group(std::make_shared<std::mutex>()), reservation(bytes), capacity(n),
          backbone(m,n,cpu,slots,flags & FD3_ADAPTIVE_SLOTS,flags & FD3_L2_PREFETCH,flags),
          speech(m,0,{}, {},n,compact), dac(m) {}
    State(State& src, ShareWeights tag)
        : group(src.group), reservation(src.reservation), capacity(src.capacity),
          backbone(src.backbone,tag), speech(src.speech,tag), dac(src.dac,tag) {}
};
// Bound to a CUDA plan, not to the host model that survives pool suspension.
struct Hybrid::ReferenceEncoder {
    std::mutex mutex;
    std::unique_ptr<CudaReference> instance;
};
std::vector<Codes> Hybrid::encode_reference(const Model& model,std::span<const float> samples) {
    const bool fits=samples.size()<=CudaReference::max_frames*2048u;
    const char* path="cpu";
    std::vector<Codes> codes;
    if (fits && encoder) {
        std::lock_guard lock(encoder->mutex);
        if (!encoder->instance) encoder->instance=std::make_unique<CudaReference>(model);
        codes=encoder->instance->encode(samples);
        path="resident";
    } else if (fits && stream_reference && !invalid) {
        auto memory=state ? state->backbone.idle_history() : std::span<float>{};
        codes=CudaReference::encode_streamed(model,samples,memory);
        path=state ? "history" : "temporary";
    } else codes=Dac::encode(model,samples);
    if (std::getenv("FD3_TRACE_REFERENCE"))
        std::fprintf(stderr,"reference backend=%s frames=%zu\n",path,codes.size());
    return codes;
}
Hybrid::Hybrid(int prefix,int capacity,size_t budget,bool q8,uint32_t schedule) : cpu(prefix),slots(capacity),mib(budget),compact(q8),flags(schedule) {
    if ((schedule & FD3_PACED_PACKETS) && !(schedule & FD3_SHORT_PACKETS))
        throw std::invalid_argument("paced delivery requires short packets");
    if ((schedule & FD3_L2_PREFETCH) && prefix!=40)
        throw std::invalid_argument("dense prefetch requires 40 CPU layers");
    if ((schedule & FD3_ADAPTIVE_SLOTS) && (prefix!=40 || !capacity))
        throw std::invalid_argument("hot expert scheduling requires 40 CPU layers and a positive slot budget");
    if (prefix==40 && capacity && (schedule & FD3_CACHE_PREFIX) && !(schedule & FD3_BATCH_PREFILL))
        throw std::invalid_argument("hot expert prefix caching requires batch prefill");
    if (prefix<0 || prefix>40 || capacity<0 || capacity>256 ||
        (prefix<40 && capacity<8) || (prefix==40 && capacity>256))
        throw std::invalid_argument("expected 0..39 CPU layers and 8..256 slots or 40 CPU layers and 0..256 slots");
}
uint32_t Hybrid::sibling_mib(uint32_t positions) {
    return uint32_t((session_bytes(rounded(positions))+unit-1)/unit);
}
std::unique_ptr<Hybrid> Hybrid::automatic(const Model& model,fd3_cuda_plan& plan,uint32_t feedback) {
    if ((feedback & FD3_TIME_EXPERTS) && feedback!=(FD3_TIME_EXPERTS|FD3_BALANCE))
        throw std::invalid_argument("expert timing requires standalone balance");
    const bool uniform=feedback & FD3_UNIFORM_SLOTS;
    feedback &= ~uint32_t(FD3_UNIFORM_SLOTS);
    const bool elastic=feedback & FD3_ELASTIC;
    if (elastic && (plan.sessions!=1 || feedback!=FD3_ELASTIC))
        throw std::invalid_argument("elastic placement requires a single standard session");
    feedback &= ~uint32_t(FD3_ELASTIC);
    size_t free;
    auto limit=headroom(free);
    if (plan.vram_mib) limit=std::min(limit,size_t(plan.vram_mib)*unit);
    const bool compact=plan.tower==FD3_COMPACT_TOWER;
    auto n=rounded(plan.positions);
    auto fixed=fixed_bytes(model,n,compact);
    auto first=Experts::budget(model,40,1);
    const PoolCost cost{fixed,session_bytes(n),first,Experts::budget(model,40,2)-first};
    auto pool=cost.fit(limit,plan.sessions);
    // Desktop auto leaves room for the compositor. Do not downsize a fully
    // resident bank, a manually capped plan or a card near the minimum.
    // Leave another 256 MiB for reference encoding and display activity.
    constexpr size_t desktop_reserve=1280*unit;
    if (elastic && !plan.vram_mib && pool && pool->slots<256 && free>desktop_reserve) {
        auto desktop=cost.fit(free-desktop_reserve,1);
        if (desktop && desktop->slots) pool=desktop;
    }
    if (!pool) {
        const auto minimum=fixed+(plan.sessions-1)*session_bytes(n);
        throw std::runtime_error(std::string(compact?"Compact":"FP16")+" Tower, "+
            std::to_string(n)+" positions, "+std::to_string(plan.sessions)+
            " session(s) need at least "+std::to_string((minimum+unit-1)/unit)+
            " MiB before expert slots. Available after reserve: "+std::to_string(limit/unit)+
            " MiB. Reduce positions or sessions"+(compact?".":", or explicitly select the compact Tower."));
    }
    // DAC convolution shapes follow the packet ramp. Changing them with the
    // lane count changes PCM rounding even when all ten codebooks match.
    // Keep paced packets opt-in on the manual path.
    uint32_t flags=FD3_CACHE_PREFIX|FD3_BATCH_PREFILL|FD3_PIPELINE|FD3_ASYNC_DAC|FD3_SHORT_PACKETS;
    flags|=FD3_L2_PREFETCH|feedback;
    if ((feedback & FD3_KV_LEASE) && (plan.sessions!=1 || n<=KvLease::rows))
        throw std::invalid_argument("KV leases require one session and space for an expert");
    const bool requires_bank=feedback & (FD3_KV_LEASE|FD3_OBSERVE|FD3_BALANCE|FD3_GUARD_L2);
    if (!pool->slots && requires_bank)
        throw std::invalid_argument("expert feedback requires a resident bank");
    if (pool->slots && !uniform) flags|=FD3_ADAPTIVE_SLOTS;
    auto engine=std::make_unique<Hybrid>(40,pool->slots,plan.vram_mib,compact,flags);
    engine->cost=cost;
    // Keep full expert residency ahead of the experimental WAV encoder.
    // Count its reservation once across forks, even before the first WAV.
#ifdef _WIN32
    // The server and the DLL can use different CRT environment snapshots.
    char ref[16]{};
    const auto length=GetEnvironmentVariableA("FD3_CUDA_REFERENCE",ref,sizeof(ref));
    const std::string_view mode(ref,length<sizeof(ref) ? length : 0);
#else
    const char* ref=std::getenv("FD3_CUDA_REFERENCE");
    const std::string_view mode=ref ? ref : "";
#endif
    if (mode=="1" && pool->slots==256 &&
        CudaReference::reservation<=limit-pool->total) {
        engine->encoder=std::make_shared<ReferenceEncoder>();
        engine->reference_bytes=CudaReference::reservation;
        engine->cost.fixed+=engine->reference_bytes;
        pool->total+=engine->reference_bytes;
    } else if ((mode=="1" || mode=="stream") && !feedback && pool->slots<256 && n>=384) {
        // Each fork owns its history. The exclusive operation guard on
        // that handle keeps its 30 recurrent and 10 attention states idle
        // during encoding, even while another lane decodes. No KV leases.
        engine->stream_reference=true;
    }
    engine->cost.requires_bank=requires_bank;
    engine->fixed_context=n;
    engine->session_limit=elastic ? 8 : plan.sessions;
    plan.positions=uint32_t(n);
    plan.slots=pool->slots;
    plan.scheduling=flags;
    plan.free_mib=uint32_t(free/unit);
    plan.estimated_mib=uint32_t((pool->total+unit-1)/unit);
    return engine;
}

Hybrid::Hybrid(Hybrid& source, ShareWeights tag, fd3_cuda_pressure* pressure)
    : prefixes(source.prefixes), cpu(source.cpu), slots(source.slots), mib(source.mib), fixed_context(source.fixed_context),
      session_limit(source.session_limit), encoder(source.encoder), stream_reference(source.stream_reference),
      reference_bytes(source.reference_bytes),
      compact(source.compact), flags(source.flags), cost(source.cost) {
    if (cpu!=40) throw std::invalid_argument("mutable LRU caches cannot be shared");
    if (!source.state) throw std::logic_error("warm up CUDA before creating sessions");
    auto& src=*source.state;
    std::lock_guard guard(*src.group);
    const size_t live=src.group.use_count();
    if (session_limit && live>=session_limit)
        throw std::length_error("CUDA session limit reached");
    if (pressure && !session_limit)
        throw std::invalid_argument("pool fork requires automatic placement");
    const size_t extra=session_bytes(src.capacity);
    const size_t target=pressure ? session_limit : live+1;
    const size_t planned=src.reservation+(target-1)*extra;
    if (mib && planned>mib*unit)
        throw std::runtime_error("insufficient CUDA budget for another session");
    size_t available;
    const size_t needed=(target-live)*extra;
    if (needed>headroom(available)) {
        if (pressure) {
            const auto required=needed+margin;
            pressure->free_mib=uint32_t(available/unit);
            pressure->required_mib=uint32_t((required+unit-1)/unit);
            const auto next=cost.retry(planned,unsigned(target),required-available);
            if (next && next->slots<unsigned(slots))
                pressure->retry_mib=uint32_t((next->total+unit-1)/unit);
        }
        throw std::runtime_error("insufficient CUDA budget for another session");
    }
    state=std::make_unique<State>(src,tag);
}
double Hybrid::tune(unsigned op,const uint32_t* config) {
    if (!state || invalid) throw std::logic_error("warm up a CUDA session before tuning");
    return state->backbone.tune(op,config);
}
void Hybrid::rank_experts(std::span<const uint32_t> counts) {
    if (state || cpu!=40 || !slots || invalid)
        throw std::logic_error("expert profile requires a fresh CUDA plan with resident slots");
    if (counts.size()!=40*256) throw std::invalid_argument("expected 40 x 256 expert counts");
    uint64_t expected=0;
    for (unsigned i=0; i<counts.size(); i+=256) {
        uint64_t total=0;
        uint32_t peak=0;
        for (unsigned j=i; j<i+256; ++j) {
            total+=counts[j];
            peak=std::max(peak,counts[j]);
        }
        if (!total || total%8 || peak>total/8 || (i && total!=expected))
            throw std::invalid_argument("inconsistent top-8 expert counts");
        expected=total;
    }
    expert_profile.assign(counts.begin(),counts.end());
    cost.requires_bank=true;
}
Hybrid::~Hybrid()=default;

void Hybrid::warmup_icl(const Model& model,std::span<const int> header,bool prefault) {
    if (invalid || !state) throw std::logic_error("run a CUDA warmup before preparing ICL");
    if (!(flags & FD3_CACHE_PREFIX) || !(flags & FD3_BATCH_PREFILL))
        throw std::logic_error("ICL warmup requires prefix caching and batch prefill");
    auto& s=*state;
    const auto n=header.size();
    if (!n || n>=s.capacity) throw std::length_error("reference header exceeds context");
    int device{};
    if (cudaGetDevice(&device)!=cudaSuccess) throw std::runtime_error("CUDA device unavailable");
    if (prefault) {
        if (s.backbone.uses_ssd()) throw std::logic_error("ICL prefault is incompatible with SSD mode");
        model.prefault_icl();
    }
    PrefixFormat format{device,cpu,compact,true};
    format.instruction=true;
    PrefixKey key{format,header,{}};
    if (prefixes->restore(key,[](auto){},false,false)) return;
    const auto split=s.backbone.prefix_floats(n);
    const auto total=split+s.speech.prefix_floats(n);
    try {
        if (prefixes->save(key,total,[&](std::span<float> dest) {
            auto activity=s.backbone.begin(nullptr);
            s.speech.reset(0,{},header);
            const auto& tokens=model["model.language_model.embed_tokens.weight"];
            std::vector<Vec> rows;
            rows.reserve(n);
            for (int id : header) rows.push_back(tokens.row(id));
            auto hidden=s.backbone.prefill(rows,false);
            s.speech.prefill_batch(hidden,{});
            s.backbone.save_prefix(dest.first(split));
            s.speech.save_prefix(dest.subspan(split));
        })) return;
    } catch(...) {
        invalid=state->group.use_count()>1;
        state.reset();
        throw;
    }
    if (!prefixes->restore(key,[](auto){},true,false))
        throw std::runtime_error("insufficient prefix cache for ICL warmup");
}

Finish Hybrid::run(const Model& model,const Request& r,const Sink& sink,std::ostream* trace) {
    validate(r);
    if (invalid) throw std::runtime_error("recreate the failed shared CUDA session");
    size_t n=r.prompt.size()+r.max_frames;
    if (fixed_context && n>fixed_context)
        throw std::length_error("prompt and frame limit exceed the planned CUDA context");
    n=std::max(n,fixed_context);
    if (!state || state->capacity<n) {
        if (state && state->group.use_count()>1)
            throw std::length_error("request exceeds shared CUDA context, increase warmup capacity");
        state.reset();
        n=rounded(n);
        size_t available,total;
        size_t limit=headroom(available);
        if(mib) limit=std::min(limit,mib*unit);
        size_t fixed=fixed_bytes(model,n,compact);
        size_t bank=Experts::budget(model,cpu,slots);
        if(fixed+bank>limit)
            throw std::runtime_error("CUDA plan needs "+std::to_string((fixed+bank+unit-1)/unit)+
                " MiB, available after reserve "+std::to_string(limit/unit)+" MiB");
        if(trace) *trace<<"plan positions="<<n<<" fixed="<<fixed<<" bank="<<bank<<" available="<<available<<'\n';
        state=std::make_unique<State>(model,n,cpu,slots,compact,flags,fixed+bank+reference_bytes);
        state->backbone.rank_experts(expert_profile);
        if (trace) {
            size_t after;
            if (cudaMemGetInfo(&after,&total)==cudaSuccess)
                *trace<<"device free_before="<<available<<" free_after="<<after<<" total="<<total<<'\n';
        }
    }
    if(trace) *trace<<"cuda cpu_layers="<<cpu<<" slots="<<slots<<" compact="<<compact<<'\n';
    auto& s=*state;
    try {
        // Code-only benchmark traces must exercise the same resident graphs as production.
#ifdef FD3_BATCH_BENCH
        auto activity=s.backbone.begin(nullptr);
#else
        auto activity=s.backbone.begin(trace);
#endif
        s.speech.reset(r.seed,r.sampling,r.prompt);
#ifndef FD3_BATCH_BENCH
        s.speech.sampler().trace(trace!=nullptr);
#endif
        s.dac.reset();
        int device{};
        if (cudaGetDevice(&device)!=cudaSuccess) throw std::runtime_error("CUDA device unavailable");
        auto result=stream(model,r,sink,trace,s.backbone,s.speech,s.dac,true,flags,
                           flags & FD3_CACHE_PREFIX ? prefixes.get() : nullptr,
                           {device,cpu,compact,bool(flags & FD3_BATCH_PREFILL)});
        if(trace) s.backbone.report(*trace);
        return result;
    } catch(...) {
        invalid=state->group.use_count()>1;
        state.reset();
        throw;
    }
}
#endif
}
