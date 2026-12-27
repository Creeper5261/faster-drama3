// Offline timing only. No oracle codes are fed to the real sampler.
// Usage: fd3-pair-lab MODEL NEW_DIR SLOTS ROUNDS RATES [--profile COUNTS] INPUT...
// Each input contains seed, frame limit, prompt length, text token IDs,
// then N followed by N full rows of ten codebook IDs (N=0 to record).
// Optional suffix: prefix PREFIX_ROWS N followed by N "ref POSITION C0 ... C9".
// Use RATE:K for K draft frames (1..3, default 1).
// Rates: -4 repeat after a run of three, -3 previous logits with shared RNG, -2 repeat, -1 serial, or
// 0/25/50/75/100 controlled hit percentages, comma-separated.
// Rounds=0 runs one diagnostic pass with numeric fingerprints and routes.
#include "hybrid.hpp"
#include "trial.hpp"
#include "../trace_io.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs=std::filesystem;
using namespace fd3;
using namespace fd3::pair_lab;

namespace {
using bench::Input;
using bench::output;
void run(Hybrid& engine,const Model& model,const Input& item,const fs::path& dest,
         int rate,unsigned phase,bool tracing,int depth=1) {
    if (!fs::create_directory(dest)) throw std::runtime_error("duplicate run");
    const auto& request=item.request;
    Trial trial(item.reference,rate,phase,depth);
    trial.profile=tracing;
    trial.frames.reserve(request.max_frames);
    trial.attempts.reserve(request.max_frames);
    trial.windows.reserve(request.max_frames);
    trial.capture=tracing && rate==-1;
    if (trial.capture) trial.teacher.reserve(request.max_frames*(2048+4097+4096));
    if (rate>=0 && item.reference.empty()) throw std::invalid_argument("missing proposal source");
    std::vector<int16_t> pcm;
    pcm.reserve(request.max_frames*2048);
    std::vector<std::pair<size_t,double>> packets;
    packets.reserve(request.max_frames);
    std::ofstream trace;
    if (tracing) trace=output(dest/"decode.trace");
    current=&trial;
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    auto ms=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
    auto finish=engine.run(model,request,[&](std::span<const int16_t> part) {
        packets.emplace_back(part.size(),ms());
        pcm.insert(pcm.end(),part.begin(),part.end());
        return true;
    },tracing?&trace:nullptr);
    const double wall=ms();
    current=nullptr;
    auto codes=output(dest/"frames.fixed");
    codes<<request.seed<<' '<<request.max_frames<<' '<<request.prompt.size()<<'\n';
    for(int id:request.prompt) codes<<id<<' ';
    codes<<'\n'<<trial.frames.size()<<'\n';
    for (const auto& f:trial.frames) {
        for(int c:f) codes<<c<<' ';
        codes<<'\n';
    }
    item.write_prefix(codes);
    codes.close();
    auto data=output(dest/"audio.pcm");
    data.write(reinterpret_cast<const char*>(pcm.data()),std::streamsize(pcm.size()*sizeof(int16_t)));
    data.close();
    if (trial.capture) {
        if (trial.teacher.size()!=trial.frames.size()*(2048+4097+4096))
            throw std::runtime_error("incomplete serial draft trace");
        auto raw=output(dest/"teacher.f32");
        raw.write(reinterpret_cast<const char*>(trial.teacher.data()),
                  std::streamsize(trial.teacher.size()*sizeof(float)));
        raw.close();
    }
    auto meta=output(dest/"events.tsv");
    meta<<"run\t"<<engine.slots<<'\t'<<rate<<'\t'<<phase<<'\t'<<int(finish)<<'\t'<<wall<<'\n';
    for(auto [count,t]:packets) meta<<"pcm\t"<<count<<'\t'<<t<<'\n';
    size_t hits=0;
    for(auto a:trial.attempts) {
        hits+=a.hit;
        meta<<"try\t"<<a.frame<<'\t'<<a.c0<<'\t'<<a.c1<<'\t'<<a.hit<<'\n';
    }
    meta.close();
    auto blocks=output(dest/"windows.tsv");
    for (auto w:trial.windows) blocks<<w.anchor<<'\t'<<w.count<<'\t'<<w.accepted<<'\n';
    blocks.close();
    if (tracing) {
        auto times=output(dest/"profile.tsv");
        for (auto w:trial.windows)
            times<<w.anchor<<'\t'<<w.draft_ms<<'\t'<<w.verify_ms<<'\n';
        times.close();
    }
    std::cout<<dest.filename().string()<<" frames="<<trial.frames.size()<<" hit="<<hits
             <<'/'<<trial.attempts.size()<<" ms="<<wall<<std::endl;
    if (!trial.tentative.empty() || pcm.empty() || pcm.size()!=2048*trial.frames.size() ||
        finish!=(trial.frames.size()==request.max_frames?Finish::limit:Finish::eos))
        throw std::runtime_error("pending trial, bad PCM or unexpected stop");
    if (!item.reference.empty() && trial.frames!=item.reference)
        throw std::runtime_error("code divergence at frame "+std::to_string(
            std::mismatch(item.reference.begin(),item.reference.end(),trial.frames.begin(),trial.frames.end())
                .first-item.reference.begin()));
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<7) throw std::invalid_argument("expected MODEL NEW_DIR SLOTS ROUNDS RATES [--profile COUNTS] INPUT...");
    fs::path root(argv[2]);
    int slots=std::stoi(argv[3]), rounds=std::stoi(argv[4]);
    if (slots<=0 || slots>256 || rounds<0 || rounds>100) throw std::invalid_argument("slots or rounds");
    std::vector<std::pair<int,int>> rates;
    std::istringstream opts(argv[5]);
    for(std::string s;std::getline(opts,s,',');) {
        auto pos=s.find(':');
        int p=std::stoi(s), depth=1;
        if (pos!=s.npos) {
            auto suffix=s.substr(pos+1);
            depth=std::stoi(suffix);
            if (depth<1 || depth>CudaBackbone::max_drafts || std::to_string(depth)!=suffix ||
                (p==-1 && depth!=1)) throw std::invalid_argument("draft depth");
        }
        auto entry=std::pair{p,depth};
        if (p<Trial::gated || p>100 || (p>0 && p%25) || std::to_string(p)!=s.substr(0,pos) ||
            std::find(rates.begin(),rates.end(),entry)!=rates.end()) throw std::invalid_argument("rate");
        rates.push_back(entry);
    }
    if (rates.empty()) throw std::invalid_argument("no rates");
    std::vector<Input> inputs;
    const bool ranked=std::string(argv[6])=="--profile";
    if (ranked && argc<9) throw std::invalid_argument("expected profile and input");
    for (int i=ranked?8:6;i<argc;++i) inputs.emplace_back(argv[i],true);
    if (!fs::create_directory(root)) throw std::runtime_error("use a fresh output directory");
    Model model(argv[1]);
    constexpr unsigned flags=FD3_CACHE_PREFIX|FD3_BATCH_PREFILL|FD3_PIPELINE|FD3_ASYNC_DAC|
                             FD3_SHORT_PACKETS|FD3_L2_PREFETCH|FD3_ADAPTIVE_SLOTS;
    Hybrid engine(40,slots,0,true,flags);
    if (ranked) {
        std::ifstream profile(argv[7]);
        std::vector<uint32_t> counts(40*256);
        for (auto& n:counts) {
            uint64_t value;
            if (!(profile>>value) || value>UINT32_MAX) throw std::invalid_argument("invalid expert profile");
            n=uint32_t(value);
        }
        if (!(profile>>std::ws).eof()) throw std::invalid_argument("unexpected profile data");
        engine.rank_experts(counts);
    }
    engine.fixed_context=384;
    for (const auto& x:inputs)
        engine.fixed_context=std::max(engine.fixed_context,x.request.max_frames+x.request.prompt.size());
    run(engine,model,inputs[0],root/"warm",-1,0,false);
    // Exercise abandonment with live speculative state before a fresh run.
    // The next diagnostic must still match the independently supplied codes.
    if (!rounds && inputs.front().reference.size()>=8 &&
        std::any_of(rates.begin(),rates.end(),[](auto r) { return r.second>1; })) {
        Trial abort(inputs.front().reference,100,0,3);
        current=&abort;
        auto result=engine.run(model,inputs.front().request,[&](auto) {
            return abort.tentative.empty() || !abort.windows.back().accepted;
        },nullptr);
        current=nullptr;
        if (result!=Finish::cancelled || abort.tentative.empty())
            throw std::runtime_error("missing mid-window cancellation");
        output(root/"cancelled")<<abort.frames.size()<<' '<<abort.windows.back().accepted<<'\n';
    }
    for(int r=0;r<std::max(1,rounds);++r) {
        for(size_t i=0;i<inputs.size();++i) {
            // Charge prefix creation to neither side of a hot comparison.
            if (inputs[i].request.prefix_rows) {
                auto prime=inputs[i].request;
                prime.max_frames=1;
                auto result=engine.run(model,prime,[](auto){return true;},nullptr);
                if (result!=Finish::limit) throw std::runtime_error("prefix warmup failed");
            }
            for(size_t j=0;j<rates.size();++j) {
                size_t index=(j+i)%rates.size();
                auto [rate,depth]=rates[r%2 ? rates.size()-1-index : index];
                auto name="r"+std::to_string(r)+"-q"+std::to_string(i)+"-p"+std::to_string(rate);
                if (depth>1) name+="-d"+std::to_string(depth);
                run(engine,model,inputs[i],root/name,rate,(r+i)%4,rounds==0,depth);
            }
        }
    }
    output(root/"done")<<"ok\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
