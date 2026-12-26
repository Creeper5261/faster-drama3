// fd3-prefetch-lab MODEL DATA NEW_DIR SLOTS ROUNDS POLICIES WARM INPUT...
// Policies are comma-separated: off, fixed2, markov4, mix1, dry-markov4 ...
// Zero rounds records a single diagnostic pass with per-layer signatures.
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
    explicit Policy(const std::string& spec) : name(spec) {
        if(name=="off") return;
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
struct Trial {
    Policy spec;
    const Pool& hot;
    std::unique_ptr<Predictor> learner;
    Decision pending;
    std::vector<Codes> frames;
    std::vector<Sample> rows;
    bool mismatch=false;
};
thread_local Trial* active=nullptr;

void prepare(int layer,ExpertTeam& team,const unsigned char* const* weights,
             const int* slots,bool frozen) {
    if(!active || !active->learner) return;
    auto& t=*active;
    if(t.rows.size()<40) {
        t.mismatch|=!frozen;
        for(int id=0;id<256;++id) t.mismatch|=bool(t.hot[layer][id])!=(slots[id]>=0);
    }
    t.pending=t.learner->predict(layer,t.spec.method);
    const Pick& p=t.pending.pick[t.spec.method];
    if(t.spec.read && !t.mismatch) warm(team,weights,p.ids.data(),int(p.count));
}

void observe(int layer,const int* ids) {
    if(!active) return;
    auto& t=*active;
    Sample& s=t.rows.emplace_back();
    std::copy_n(ids,8,s.actual.begin());
    if(!t.learner) return;
    s.guesses=t.pending.pick[t.spec.method].ids;
    t.learner->observe(layer,s.actual,t.pending,t.spec.method);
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
    Trial trial{spec,hot,{}, {}, {}, {}};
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
