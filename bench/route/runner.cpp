// fd3-prefetch-lab MODEL DATA NEW_DIR SLOTS ROUNDS POLICIES WARM INPUT...
// Policies are comma-separated: off, fixed2, markov4, mix1, dry-markov4 ...
// clipN, staticN and emptyN use N interruptible worker lanes (1/2/4/8).
// drainN keeps the identical access order without cancellation. halfN
// limits reads to the first two guesses. boundNS rotates dry/drain/half/clip.
// Zero rounds records a single diagnostic pass with per-layer signatures.
// scanS varies lanes within a request, raceNS rotates four read controls
// with S in [0,3]. All arms evaluate the same Markov predictor.
#include "hybrid.hpp"
#include "../trace_io.hpp"
#include "predict.hpp"
#include "probe.hpp"
#include "warm.hpp"
#include <chrono>
#include <iostream>
#include <sstream>

namespace fs=std::filesystem;
using namespace fd3;
using bench::Input;
using bench::output;
using Clock=std::chrono::steady_clock;

namespace fd3::routing {
struct Policy {
    std::string name;
    Method method=fixed;
    unsigned budget=0;
    bool read=false;
    int shift=-1;
    enum Mode { normal, clipped, baseline, empty, scan, race, drain, half, bound } mode=normal;
    int lanes=0;
    bool interruptible() const { return mode!=normal; }
    explicit Policy(const std::string& spec) : name(spec) {
        if(name=="off") return;
        if(name.starts_with("clip") || name.starts_with("static") || name.starts_with("empty") ||
           name.starts_with("race") || name.starts_with("scan") || name.starts_with("bound") ||
           name.starts_with("drain") || name.starts_with("half")) {
            auto key=name;
            if(name.starts_with("race") || name.starts_with("scan") || name.starts_with("bound")) {
                if(key.back()<'0' || key.back()>'3') throw std::invalid_argument("invalid phase");
                shift=key.back()-'0';
                key.pop_back();
            }
            if(key=="scan") mode=scan;
            else {
                lanes=key.back()-'0';
                key.pop_back();
                if(lanes!=1 && lanes!=2 && lanes!=4 && lanes!=8)
                    throw std::invalid_argument("invalid worker count");
                if(key=="clip") mode=clipped;
                else if(key=="static") mode=baseline;
                else if(key=="empty") mode=empty;
                else if(key=="race") mode=race;
                else if(key=="drain") mode=drain;
                else if(key=="half") mode=half;
                else if(key=="bound") mode=bound;
                else throw std::invalid_argument("invalid policy");
            }
            method=markov;
            budget=4;
            read=mode!=empty;
            return;
        }
        if(name.size()==6 && name.starts_with("cross") && name[5]>='0' && name[5]<='3') {
            shift=name[5]-'0';
            method=markov;
            budget=4;
            read=true;
            return;
        }
        read=!name.starts_with("dry-");
        for(int m=0;m<methods;++m) for(unsigned k:{1u,2u,4u}) {
            if(name==(read?"":"dry-")+std::string(names[m])+std::to_string(k)) {
                method=Method(m);
                budget=k;
                return;
            }
        }
        throw std::invalid_argument("invalid policy");
    }
};
struct Sample {
    Ids actual;
    std::array<uint8_t,4> guesses;
};
static_assert(sizeof(Sample)==12);
// Each set of four runs observes all four treatments on every frame.
// Triangular offsets cycle 0,1,3,2,2,3,1,0. Across the four shifts,
// every preceding/current arm pair occurs once per four transitions.
// This also balances residual thread activity after a read-heavy frame.
// Only current and past predictions are used. The delayed arm is a
// same-traffic control and falls back to static during its initial window.
constexpr int delay=17;
struct Trial {
    Policy spec;
    const Pool& hot;
    std::unique_ptr<Predictor> learner;
    Decision pending;
    std::vector<Codes> frames;
    std::vector<Sample> rows;
    bool mismatch=false;
    std::array<Pick,delay*40> history{};
    std::vector<std::array<double,8>> detail;
    unsigned arm=0;
    Pick selected{};
    double read_us=0;
    bool diagnostics=false;
    std::vector<Traffic> traffic;
    std::vector<std::array<double,2>> windows;
    Trial(Policy s,const Pool& p) : spec(std::move(s)),hot(p) {}
};
thread_local Trial* active=nullptr;

cudaError_t await_route(int layer,ExpertTeam& team,const unsigned char* const* weights,
                        const int* slots,bool frozen,cudaEvent_t ready) {
    if(!active || !active->learner) return cudaEventSynchronize(ready);
    auto& t=*active;
    if(t.rows.size()<40) {
        t.mismatch|=!frozen;
        for(int id=0;id<256;++id) t.mismatch|=bool(t.hot[layer][id])!=(slots[id]>=0);
    }
    t.pending=t.learner->predict(layer,t.spec.method);
    t.selected=t.pending.pick[t.spec.method];
    bool read=t.spec.read;
    if(t.spec.shift>=0) {
        unsigned frame=unsigned(t.rows.size()/40);
        t.arm=(frame*(frame+1)/2+t.spec.shift)%4;
    }
    if(t.spec.interruptible()) {
        int lanes=t.spec.lanes;
        if(t.spec.mode==Policy::scan) lanes=1<<t.arm;
        const bool race=t.spec.mode==Policy::race;
        if(t.spec.mode==Policy::baseline || (race && t.arm==2))
            t.selected=t.pending.pick[fixed];
        const bool bound=t.spec.mode==Policy::bound;
        const bool dry=(race || bound) && t.arm==0;
        const bool drain=t.spec.mode==Policy::drain || (bound && t.arm==1);
        const bool half=t.spec.mode==Policy::half || (bound && t.arm==2);
        const bool full=race && t.arm==1;
        auto start=t.diagnostics ? Clock::now():Clock::time_point{};
        auto signaled=start;
        cudaError_t status=cudaSuccess;
        auto wait=[&]() noexcept {
            status=cudaEventSynchronize(ready);
            if(t.diagnostics) signaled=Clock::now();
        };
        Traffic tx;
        if(t.mismatch || dry) {
            wait();
        } else if(full) {
            warm(team,weights,t.selected.ids.data(),4);
            std::fill_n(tx.touched,4,stripes);
            wait();
        } else {
            const int count=read ? (half ? 2 : 4) : 0;
            tx=opportunistic(team,weights,t.selected.ids.data(),count,lanes,wait,
                             drain ? ExpertTeam::OnReady::drain : ExpertTeam::OnReady::cancel);
        }
        if(t.diagnostics) {
            using Us=std::chrono::duration<double,std::micro>;
            t.read_us=Us(Clock::now()-signaled).count();
            t.windows.push_back({Us(signaled-start).count(),t.read_us});
        }
        t.traffic.push_back(tx);
        return status;
    }
    if(t.spec.shift>=0) {
        auto& past=t.history[t.rows.size()%t.history.size()];
        if(t.arm==0) read=false;
        if(t.arm==1 || t.arm==2) t.selected=t.arm==2 && past.count ? past:t.pending.pick[fixed];
        past=t.pending.pick[markov];
    }
    auto start=t.spec.shift>=0 ? Clock::now() : Clock::time_point{};
    if(read && !t.mismatch) warm(team,weights,t.selected.ids.data(),int(t.selected.count));
    if(t.spec.shift>=0) t.read_us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    return cudaEventSynchronize(ready);
}

void observe(int layer,const int* ids) {
    if(!active) return;
    auto& t=*active;
    Sample& s=t.rows.emplace_back();
    std::copy_n(ids,8,s.actual.begin());
    if(!t.learner) return;
    s.guesses=t.selected.ids;
    t.learner->observe(layer,s.actual,t.pending,t.spec.method);
}

void counters(double ready,double top,double moe,double host,double join) {
    if(!active || active->spec.shift<0) return;
    auto& t=*active;
    t.detail.push_back({double(t.arm),t.read_us,ready,top,moe,host,join,
                        double(t.pending.support)});
}

void record(const Codes& codes) {
    if(active) active->frames.push_back(codes);
}
} // namespace fd3::routing

using namespace fd3::routing;

namespace {
void train(const fs::path& data,Predictor& predictor) {
    std::ifstream manifest(data/"requests.txt");
    std::string fold,name;
    int n, seen=0;
    while(manifest>>fold>>name>>n && fold=="train") {
        if(n<1 || n>4096 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-")!=std::string::npos)
            throw std::invalid_argument("bad training manifest");
        std::ifstream in(data/(name+".bin"),std::ios::binary);
        predictor.reset_history();
        for(int f=0;f<n;++f) for(int l=0;l<40;++l) {
            Ids ids{};
            if(!in.read(reinterpret_cast<char*>(ids.data()),8)) throw std::runtime_error("short training trace");
            predictor.observe(l,ids,{});
        }
        if(in.peek()!=EOF) throw std::runtime_error("extra training rows");
        seen+=n;
    }
    if(!seen) throw std::runtime_error("no training data");
    predictor.freeze();
    std::cout<<"trained_frames="<<seen<<std::endl;
}

void run(Hybrid& engine,const Model& model,const Input& item,const fs::path& dest,
         const Pool& hot,const Predictor& snapshot,Policy spec,bool tracing) {
    if(!fs::create_directory(dest)) throw std::runtime_error("duplicate run");
    const auto& request=item.request;
    Trial trial(spec,hot);
    trial.diagnostics=tracing;
    if(spec.interruptible()) {
        trial.traffic.reserve(40*request.max_frames);
        if(tracing) trial.windows.reserve(40*request.max_frames);
    }
    if(spec.shift>=0) {
        if(!tracing) throw std::invalid_argument("crossover requires diagnostic mode");
        trial.detail.reserve(40*request.max_frames);
    }
    trial.frames.reserve(request.max_frames);
    trial.rows.reserve(40*request.max_frames);
    std::vector<int16_t> pcm;
    pcm.reserve(request.max_frames*2048);
    std::vector<std::pair<size_t,double>> packets;
    packets.reserve(request.max_frames);
    std::ofstream trace;
    if(tracing) trace=output(dest/"decode.trace");
    auto start=Clock::now();
    auto ms=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
    if(spec.budget) {
        trial.learner=std::make_unique<Predictor>(snapshot);
        trial.learner->resize(spec.budget);
    }
    const double setup=ms();
    active=&trial;
    auto finish=engine.run(model,request,[&](std::span<const int16_t> part) {
        packets.emplace_back(part.size(),ms());
        pcm.insert(pcm.end(),part.begin(),part.end());
        return true;
    },tracing?&trace:nullptr);
    active=nullptr;
    trial.learner.reset();
    const double wall=ms();
    auto codes=output(dest/"frames.fixed");
    codes<<request.seed<<' '<<request.max_frames<<' '<<request.prompt.size()<<'\n';
    for(int id:request.prompt) codes<<id<<' ';
    codes<<'\n'<<trial.frames.size()<<'\n';
    for(const auto& f:trial.frames) {
        for(int c:f) codes<<c<<' ';
        codes<<'\n';
    }
    codes.close();
    auto data=output(dest/"audio.pcm");
    data.write(reinterpret_cast<const char*>(pcm.data()),std::streamsize(pcm.size()*sizeof(int16_t)));
    data.close();
    auto rows=output(dest/"rows.bin");
    rows.write(reinterpret_cast<const char*>(trial.rows.data()),std::streamsize(trial.rows.size()*sizeof(Sample)));
    rows.close();
    if(spec.shift>=0) {
        if(trial.detail.size()!=trial.rows.size()) throw std::runtime_error("incomplete counters");
        auto counters=output(dest/"counters.f64");
        counters.write(reinterpret_cast<const char*>(trial.detail.data()),
                       std::streamsize(trial.detail.size()*sizeof(trial.detail[0])));
        counters.close();
    }
    if(spec.interruptible()) {
        if(trial.traffic.size()!=trial.rows.size()) throw std::runtime_error("incomplete traffic");
        auto tx=output(dest/"traffic.u16");
        tx.write(reinterpret_cast<const char*>(trial.traffic.data()),
                 std::streamsize(trial.traffic.size()*sizeof(Traffic)));
        tx.close();
        if(tracing) {
            if(trial.windows.size()!=trial.rows.size()) throw std::runtime_error("incomplete timing");
            auto timing=output(dest/"windows.f64");
            timing.write(reinterpret_cast<const char*>(trial.windows.data()),
                         std::streamsize(trial.windows.size()*sizeof(trial.windows[0])));
            timing.close();
        }
    }
    auto meta=output(dest/"events.tsv");
    meta<<"run\t"<<engine.slots<<"\t-1\t0\t"<<int(finish)<<'\t'<<wall<<'\n';
    for(auto [count,t]:packets) meta<<"pcm\t"<<count<<'\t'<<t<<'\n';
    meta.close();
    output(dest/"policy.tsv")<<spec.name<<'\t'<<spec.budget<<'\t'<<spec.read<<'\t'<<setup<<'\n';
    std::cout<<dest.filename().string()<<" frames="<<trial.frames.size()<<" setup="<<setup
             <<" ms="<<wall<<" layout_mismatch="<<trial.mismatch<<std::endl;
    if(trial.mismatch || pcm.empty() || pcm.size()!=2048*trial.frames.size() ||
       finish!=Finish::eos || trial.frames!=item.reference || trial.rows.size()!=40*trial.frames.size())
        throw std::runtime_error("incorrect placement, codes, routes, audio length or stop");
}
} // namespace

int main(int argc,char** argv) try {
    if(argc<9) throw std::invalid_argument("expected MODEL DATA NEW_DIR SLOTS ROUNDS POLICIES WARM INPUT...");
    const fs::path data=argv[2],root=argv[3];
    int slots=std::stoi(argv[4]), rounds=std::stoi(argv[5]);
    if((slots!=11 && slots!=36) || rounds<0 || rounds>100) throw std::invalid_argument("slots/rounds");
    std::vector<Policy> policies;
    std::istringstream list(argv[6]);
    for(std::string s;std::getline(list,s,',');) policies.emplace_back(s);
    if(policies.empty()) throw std::invalid_argument("missing policy list");
    Pool hot;
    std::ifstream mask(data/("corpus"+std::to_string(slots)+".hot"),std::ios::binary);
    if(!mask.read(reinterpret_cast<char*>(&hot),sizeof(hot)) || mask.peek()!=EOF)
        throw std::runtime_error("invalid mask");
    Predictor trained(hot,4);
    train(data,trained);
    std::vector<Input> inputs;
    for(int i=7;i<argc;++i) inputs.emplace_back(argv[i]);
    if(!fs::create_directory(root)) throw std::runtime_error("use a new output directory");
    Model model(argv[1]);
    constexpr unsigned flags=FD3_CACHE_PREFIX|FD3_BATCH_PREFILL|FD3_PIPELINE|FD3_ASYNC_DAC|
                             FD3_SHORT_PACKETS|FD3_L2_PREFETCH|FD3_ADAPTIVE_SLOTS;
    Hybrid engine(40,slots,0,true,flags);
    engine.fixed_context=384;
    for(const auto& x:inputs)
        engine.fixed_context=std::max(engine.fixed_context,x.request.max_frames+x.request.prompt.size());
    run(engine,model,inputs[0],root/"warm",hot,trained,Policy("off"),false);
    const size_t n=policies.size();
    for(int r=0;r<std::max(1,rounds);++r) for(size_t i=1;i<inputs.size();++i) {
        for(size_t j=0;j<n;++j) {
            size_t index=(i-1+r/2+(r%2?n-1-j:j))%n;
            const auto& spec=policies[index];
            auto name="r"+std::to_string(r)+"-q"+std::to_string(i-1)+"-"+spec.name;
            run(engine,model,inputs[i],root/name,hot,trained,spec,!rounds);
        }
    }
    output(root/"done")<<"ok\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
