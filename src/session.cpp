#include "session.hpp"
#include "backbone.hpp"
#include "dac.hpp"
#include "speech.hpp"
#ifdef FD3_CUDA
#include "hybrid.hpp"
#include "cuda_backbone.hpp"
#include "cuda_speech.hpp"
#include "cuda_dac.hpp"
#include "experts.hpp"
#include "placement.hpp"
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace fd3 {
namespace {
void validate(const Request& r) {
    if (r.prompt.empty() || r.prompt.size()>8192 || !r.max_frames || r.max_frames>4096)
        throw std::invalid_argument("expected 1..8192 prompt rows and 1..4096 generated frames");
}
template<class B, class T, class D>
Finish stream(const Model& model, const Request& request, const Sink& sink, std::ostream* trace,
              B& backbone, T& speech, D& dac, bool early_chunks=false) {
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
    }

    const auto& tokens = model["model.language_model.embed_tokens.weight"];
    Vec hidden;
    for (size_t i = 0; i < ids.size(); ++i) {
        hidden = backbone.step(tokens.row(ids[i]));
        if (i+1 < ids.size()) speech.prefill(hidden);
    }
    if (trace) {
        *trace << "prefill " << ids.size() << ' ' << hidden.size() << ' ' << elapsed() << "\nhidden";
        for (float z : hidden) *trace << ' ' << z;
        *trace << std::endl;
    }
    std::vector<Codes> pending;
    auto emit = [&] {
        if (pending.empty()) return true;
        auto before = elapsed();
        auto pcm = dac.decode(pending);
        if (trace) *trace << "dac_s " << elapsed()-before << '\n';
        pending.clear();
        std::vector<int16_t> data(pcm.size());
        for (size_t i = 0; i < pcm.size(); ++i) {
            if (!std::isfinite(pcm[i])) throw std::runtime_error("nonfinite PCM");
            data[i] = static_cast<int16_t>(std::lround(std::clamp(pcm[i], -1.f, 1.f)*32767));
        }
        if (trace) *trace << "pcm " << data.size() << ' ' << elapsed() << std::endl;
        return sink(data);
    };
    Codes last{};
    Finish finish = Finish::limit;
    for (size_t i = 0; i < request.max_frames; ++i) {
        double before=elapsed();
        if (i) hidden = backbone.step(speech.feedback(last));
        double middle=elapsed();
        auto frame = speech.sample(hidden);
        if (trace) *trace << "step_s " << i << ' ' << middle-before << ' ' << elapsed()-middle << '\n';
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
        pending.push_back(last);
        // After the one-frame first packet an eight-frame wait can underrun
        // even at 37 ms/frame. Build up playback credit with eight short blocks.
        size_t chunk = early_chunks && i<=32 ? 4 : 8;
        if ((i == 0 || pending.size() == chunk) && !emit()) return Finish::cancelled;
    }
    return emit() ? finish : Finish::cancelled;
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
struct Hybrid::State {
    size_t capacity;
    CudaBackbone backbone;
    CudaSpeech speech;
    CudaDac dac;
    State(const Model& m,size_t n,int cpu,int slots,bool compact)
        : capacity(n), backbone(m,n,cpu,slots), speech(m,0,{}, {},n,compact), dac(m) {}
};
Hybrid::Hybrid(int prefix,int capacity,size_t budget,bool q8) : cpu(prefix),slots(capacity),mib(budget),compact(q8) {
    if (prefix<0 || prefix>40 || capacity<0 || capacity>256 ||
        (prefix<40 && capacity<8) || (prefix==40 && capacity!=0))
        throw std::invalid_argument("expected 0..39 CPU layers and 8..256 slots or 40 CPU layers and 0 slots");
}
Hybrid::~Hybrid()=default;
Finish Hybrid::run(const Model& model,const Request& r,const Sink& sink,std::ostream* trace) {
    validate(r);
    std::unique_lock guard(lock,std::try_to_lock);
    if (!guard) throw std::runtime_error("CUDA handle already in use");
    size_t n=r.prompt.size()+r.max_frames;
    if (!state || state->capacity<n) {
        state.reset();
        n=(n+127)/128*128;
        size_t available,total;
        auto status=cudaMemGetInfo(&available,&total);
        if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        constexpr size_t unit=1u<<20, margin=384*unit;
        size_t limit=available>margin?available-margin:0;
        if(mib) limit=std::min(limit,mib*unit);
        size_t fixed=CudaBackbone::budget(model,n)+CudaSpeech::budget(model,n,compact)+CudaDac::budget(model,n);
        size_t bank=Experts::budget(model,cpu,slots);
        if(fixed+bank>limit)
            throw std::runtime_error("CUDA plan needs "+std::to_string((fixed+bank+unit-1)/unit)+
                " MiB, available after reserve "+std::to_string(limit/unit)+" MiB");
        if(trace) *trace<<"plan positions="<<n<<" fixed="<<fixed<<" bank="<<bank<<" available="<<available<<'\n';
        state=std::make_unique<State>(model,n,cpu,slots,compact);
    }
    if(trace) *trace<<"cuda cpu_layers="<<cpu<<" slots="<<slots<<" compact="<<compact<<'\n';
    auto& s=*state;
    try {
        s.backbone.reset(trace);
        s.speech.reset(r.seed,r.sampling,r.prompt);
        s.dac.reset();
        auto result=stream(model,r,sink,trace,s.backbone,s.speech,s.dac,true);
        if(trace) s.backbone.report(*trace);
        return result;
    } catch(...) {
        state.reset();
        throw;
    }
}
#endif
}
