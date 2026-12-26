// Offline timing only. No oracle codes are fed to the real sampler.
// Usage: fd3-pair-lab MODEL NEW_DIR SLOTS ROUNDS RATES INPUT...
// Each input contains seed, frame limit, prompt length, text token IDs,
// then N followed by N full rows of ten codebook IDs (N=0 to record).
// Rates: -3 previous logits with shared RNG, -2 repeat, -1 serial, or
// 0/25/50/75/100 controlled hit percentages, comma-separated.
// Rounds=0 runs one diagnostic pass with numeric fingerprints and routes.
#include "hybrid.hpp"
#include "trial.hpp"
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
struct Input {
    Request request{};
    std::vector<Codes> reference;
    explicit Input(const char* file) {
        std::ifstream in(file);
        int n;
        if (!(in>>request.seed>>request.max_frames>>n) || n<1 || n>8192 ||
            !request.max_frames || request.max_frames>4096)
            throw std::invalid_argument("invalid request");
        request.prompt.resize(n);
        for (int& id:request.prompt)
            if (!(in>>id) || id<0 || id>=252288) throw std::invalid_argument("token");
        if (!(in>>n) || n<0 || size_t(n)>request.max_frames) throw std::invalid_argument("frame count");
        reference.resize(n);
        for (auto& row:reference) for (int& id:row)
            if (!(in>>id) || id<0 || id>=4096) throw std::invalid_argument("code");
        std::string junk;
        if (in>>junk) throw std::invalid_argument("trailing data");
    }
};

std::ofstream output(const fs::path& file) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(file,std::ios::binary);
    out<<std::setprecision(14);
    return out;
}
void run(Hybrid& engine,const Model& model,const Input& item,const fs::path& dest,
         int rate,unsigned phase,bool tracing) {
    if (!fs::create_directory(dest)) throw std::runtime_error("duplicate run");
    const auto& request=item.request;
    Trial trial(item.reference,rate,phase);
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
    if (argc<7) throw std::invalid_argument("expected MODEL NEW_DIR SLOTS ROUNDS RATES INPUT...");
    fs::path root(argv[2]);
    int slots=std::stoi(argv[3]), rounds=std::stoi(argv[4]);
    if (slots<=0 || slots>256 || rounds<0 || rounds>100) throw std::invalid_argument("slots or rounds");
    std::vector<int> rates;
    std::istringstream opts(argv[5]);
    for(std::string s;std::getline(opts,s,',');) {
        int p=std::stoi(s);
        if ((p<Trial::stale || p>100 || (p>0 && p%25)) || std::to_string(p)!=s ||
            std::find(rates.begin(),rates.end(),p)!=rates.end()) throw std::invalid_argument("rate");
        rates.push_back(p);
    }
    if (rates.empty()) throw std::invalid_argument("no rates");
    std::vector<Input> inputs;
    for (int i=6;i<argc;++i) inputs.emplace_back(argv[i]);
    if (!fs::create_directory(root)) throw std::runtime_error("use a fresh output directory");
    Model model(argv[1]);
    constexpr unsigned flags=FD3_CACHE_PREFIX|FD3_BATCH_PREFILL|FD3_PIPELINE|FD3_ASYNC_DAC|
                             FD3_SHORT_PACKETS|FD3_L2_PREFETCH|FD3_ADAPTIVE_SLOTS;
    Hybrid engine(40,slots,0,true,flags);
    engine.fixed_context=384;
    for (const auto& x:inputs)
        engine.fixed_context=std::max(engine.fixed_context,x.request.max_frames+x.request.prompt.size());
    run(engine,model,inputs[0],root/"warm",-1,0,false);
    for(int r=0;r<std::max(1,rounds);++r) {
        for(size_t i=0;i<inputs.size();++i) {
            for(size_t j=0;j<rates.size();++j) {
                size_t index=(j+i)%rates.size();
                int rate=rates[r%2 ? rates.size()-1-index : index];
                auto name="r"+std::to_string(r)+"-q"+std::to_string(i)+"-p"+std::to_string(rate);
                run(engine,model,inputs[i],root/name,rate,(r+i)%4,rounds==0);
            }
        }
    }
    output(root/"done")<<"ok\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
