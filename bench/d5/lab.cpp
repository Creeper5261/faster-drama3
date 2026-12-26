// Serial diagnostic driver. The public API never consumes oracle inputs.
#include "lab.hpp"
#include "hybrid.hpp"
#include "precision.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace fd3::lab {
enum class Intervention { free, locked, point, ids, full };

struct Route {
    std::array<int,8> ids;
    std::array<float,8> prob;
};

namespace {
struct Trial {
    Intervention mode;
    Request request;
    std::vector<Codes> target;
    std::vector<Route> routes;
    std::vector<int> decisions;
    std::ofstream scores;
    int changed=0;
    explicit Trial(Intervention kind, const std::filesystem::path& path) : mode(kind) {
        std::ifstream f(path);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        int p;
        f >> request.seed >> request.max_frames >> p;
        if (p<=0 || p>384 || !request.max_frames || request.max_frames>384-p)
            throw std::invalid_argument("invalid context length");
        request.prompt.resize(p);
        for (int& id:request.prompt) {
            f >> id;
            if (id<0 || id>=252288) throw std::invalid_argument("invalid prompt");
        }
        if (mode!=Intervention::free) {
            int n;
            f >> n;
            if (n<=0 || n>=int(request.max_frames)) throw std::invalid_argument("invalid frame count");
            target.resize(n);
            for(auto& frame:target) for(int& code:frame) {
                f >> code;
                if (code<0 || code>=4096) throw std::invalid_argument("invalid speech code");
            }
            if (mode!=Intervention::locked) {
                routes.resize((p+n)*40);
                for(auto& r:routes) {
                    bool seen[256]{};
                    float total=0;
                    for (int& id:r.ids) {
                        f >> id;
                        if (id<0 || id>=256 || seen[id]) throw std::invalid_argument("invalid route");
                        seen[id]=true;
                    }
                    for(float& w:r.prob) {
                        f >> w;
                        if (!(w>=0 && w<=1)) throw std::invalid_argument("invalid probability");
                        total+=w;
                    }
                    if (std::abs(total-1)>1e-5f) throw std::invalid_argument("unnormalized route");
                }
            }
        }
        if (!f.eof() && !(f >> std::ws).eof()) throw std::invalid_argument("unexpected trailing data");
        decisions.reserve(request.max_frames*10);
    }
};
// Single request in flight. Only the sampler writes decisions. The pipeline
// joins its residual task before starting the following semantic draw.
Trial* current=nullptr;
}

void route(int pos,int layer,const float* logits,int* ids,float* prob,std::ostream* trace) {
    auto& t=*current;
    if (t.routes.empty()) return;
    const auto& r=t.routes.at(size_t(pos)*40+layer);
    if (trace) {
        *trace<<"natural "<<pos<<' '<<layer;
        for(int k=0;k<8;++k) *trace<<' '<<ids[k]<<' '<<prob[k];
        *trace<<'\n';
    }
    if (t.mode==Intervention::point) {
        if (t.changed || std::is_permutation(ids,ids+8,r.ids.begin())) return;
        if (!std::equal(ids,ids+7,r.ids.begin()))
            throw std::runtime_error("first change is not a single boundary swap");
    }
    ++t.changed;
    std::copy(r.ids.begin(),r.ids.end(),ids);
    if (t.mode==Intervention::full) {
        std::copy(r.prob.begin(),r.prob.end(),prob);
    } else {
        float total=0;
        for(int k=0;k<8;++k) total+=(prob[k]=std::exp(logits[ids[k]]-logits[ids[0]]));
        if (!std::isfinite(total)) throw std::runtime_error("invalid forced softmax");
        for(int k=0;k<8;++k) prob[k]/=total;
    }
}

int feedback(bool semantic,int choice,std::span<const float> logits) {
    auto& t=*current;
    size_t index=t.decisions.size(), frame=index/10, book=index%10;
    if (semantic!=(book==0)) throw std::logic_error("invalid draw order");
    if (t.scores.is_open()) {
        if (logits.size()!=4096+size_t(semantic)) throw std::logic_error("wrong raw logit width");
        t.scores.write(reinterpret_cast<const char*>(logits.data()),logits.size_bytes());
    }
    t.decisions.push_back(choice-int(semantic));
    if (t.mode==Intervention::free) return choice;
    if (frame==t.target.size() && semantic) return 0;
    return t.target.at(frame)[book]+int(semantic);
}

void run(Hybrid& engine,const Model& model,Trial& t,const std::filesystem::path& path,bool trace) {
    using Clock=std::chrono::steady_clock;
    std::ofstream log;
    if(trace) {
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log.open(path.string()+".trace");
        // One FP32 C0 band (including EOS) then nine FP32 residual heads.
        // The last step has C0 only. Never enable output during timing.
        t.scores.exceptions(std::ios::failbit | std::ios::badbit);
        t.scores.open(path.string()+".f32",std::ios::binary);
        log<<"lab feedback="<<(t.target.empty() ? "free" : "forced")
           <<" route="<<(t.routes.empty() ? "native" : "oracle")<<'\n';
    }
    t.decisions.clear();
    t.changed=0;
    current=&t;
    std::vector<int16_t> pcm;
    pcm.reserve(t.request.max_frames*2048);
    double first=0,last=0;
    const auto start=Clock::now();
    auto ms=[&] {return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
    auto finish=engine.run(model,t.request,[&](std::span<const int16_t> packet) {
        last=ms();
        if(pcm.empty()) first=last;
        pcm.insert(pcm.end(),packet.begin(),packet.end());
        return true;
    },trace ? &log : nullptr);
    double wall=ms();
    current=nullptr;
    if (trace) {
        log<<"finish "<<(finish==Finish::eos ? "eos" : "incomplete")<<'\n';
        log.close();
        t.scores.close();
    }
    size_t frames=pcm.size()/2048;
    if (finish!=Finish::eos || !frames || pcm.size()!=frames*2048 ||
        t.decisions.size()!=frames*10+1 || (!t.target.empty() && frames!=t.target.size()))
        throw std::runtime_error("incomplete run");
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path.string()+".pcm",std::ios::binary);
    output.write(reinterpret_cast<const char*>(pcm.data()),pcm.size()*sizeof(int16_t));
    output.close();
    output.open(path.string()+".choices");
    for(size_t i=0;i<t.decisions.size();++i)
        output<<t.decisions[i]<<(i%10==9 ? '\n' : ' ');
    output.close();
    output.open(path.string()+".mode");
    output<<(t.target.empty() ? "free" : "forced")<<' '<<int(t.mode)<<' '
          <<int(math)<<' '<<engine.slots<<' '<<t.request.seed<<' '<<t.request.max_frames;
    for (int id:t.request.prompt) output<<' '<<id;
    output<<'\n';
    output.close();
    std::cout<<path.filename().string()<<' '<<frames<<' '<<t.changed<<' '
             <<std::setprecision(10)<<first<<' '<<last<<' '<<wall<<std::endl;
}
}

int main(int argc,char** argv) try {
    using namespace fd3;
    using namespace fd3::lab;
    if (argc<8) throw std::invalid_argument(
        "model output free|locked|point|ids|full slots rounds native|both|input|middle|fp|tree|fold|both-tree|both-fold|native-fold case... (0 rounds for tracing)");
    std::vector<std::string> names={"free","locked","point","ids","full"};
    auto it=std::find(names.begin(),names.end(),argv[3]);
    int slots=std::stoi(argv[4]), rounds=std::stoi(argv[5]);
    if (it==names.end() || rounds<0 || (slots!=0 && slots!=11)) throw std::invalid_argument("bad mode");
    auto mode=Intervention(it-names.begin());
    if (mode>Intervention::locked && slots)
        throw std::invalid_argument("forced host routes require zero resident experts");
    std::vector<std::string> arithmetic={"native","both","input","middle","fp","tree","fold","both-tree","both-fold","native-fold"};
    auto policy=std::find(arithmetic.begin(),arithmetic.end(),argv[6]);
    if (policy==arithmetic.end()) throw std::invalid_argument("unknown expert arithmetic");
    math=Math(policy-arithmetic.begin());
    if (math!=Math::native && slots) throw std::invalid_argument("precision controls require zero slots");
    std::vector<Trial> cases;
    for (int i=7;i<argc;++i) cases.emplace_back(mode,argv[i]);
    std::filesystem::path out(argv[2]);
    if (!std::filesystem::create_directory(out)) throw std::runtime_error("need new output directory");
    Model model{argv[1]};
    unsigned flags=FD3_BATCH_PREFILL|FD3_PIPELINE|FD3_ASYNC_DAC|FD3_SHORT_PACKETS;
    if (slots) flags|=FD3_CACHE_PREFIX|FD3_ADAPTIVE_SLOTS|FD3_L2_PREFETCH;
    Hybrid engine(40,slots,4974,false,flags);
    engine.fixed_context=384;
    if(rounds) run(engine,model,cases.front(),out/"warm",false);
    for(int j=0;j<std::max(rounds,1);++j)
        for(size_t i=0;i<cases.size();++i)
            run(engine,model,cases[i],out/(std::to_string(j)+"-"+std::to_string(i+1)),!rounds);
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<std::endl;
    return 1;
}
