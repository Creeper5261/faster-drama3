// Usage: replay TRACE_DIR HOT_MASK NEW_DIR BUDGET SHUFFLE_SEED
// Train on the designated prompts once. Each scored request starts from
// the identical snapshot, without past frames or labels of other requests.
#include "predict.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

using namespace fd3::routing;
namespace fs=std::filesystem;
using Frame=std::array<Ids,40>;
using Clock=std::chrono::steady_clock;

template<class T>
void read(const fs::path& path,T* data,size_t n) {
    std::ifstream in(path,std::ios::binary);
    if(!in.read(reinterpret_cast<char*>(data),sizeof(T)*n) || in.peek()!=EOF)
        throw std::runtime_error("input size mismatch");
}
template<class T>
void write(const fs::path& path,const std::vector<T>& data) {
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(data.data()),sizeof(T)*data.size());
    out.close();
}

struct Record {
    uint8_t ids[methods][4]{};
    uint8_t provider[4]{}, support=0, selected=0;
};
static_assert(sizeof(Record)==30 && sizeof(Frame)==320);

int main(int argc,char** argv) try {
    if(argc!=6) throw std::invalid_argument("expected data, hot mask, output, budget, shuffle seed");
    const fs::path base=argv[1], out=argv[3];
    Pool hot;
    read(argv[2],&hot,1);
    int k=std::stoi(argv[4]);
    const unsigned seed=std::stoul(argv[5]);
    std::mt19937 rng(seed);
    for(auto& layer:hot)
        if(std::count(layer.begin(),layer.end(),0)<k || *std::max_element(layer.begin(),layer.end())>1)
            throw std::invalid_argument("invalid mask");
    Predictor trained(hot,k);
    if(!fs::create_directory(out)) throw std::runtime_error("need fresh destination");
    std::ifstream manifest(base/"requests.txt");
    std::string split,name;
    int count;
    bool trained_one=false, scoring=false;
    std::vector<std::vector<Frame>> timer;
    while(manifest>>split>>name>>count) {
        if(count<1 || count>4096 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-")!=std::string::npos)
            throw std::invalid_argument("invalid record");
        std::vector<Frame> frames(count);
        read(base/(name+".bin"),frames.data(),frames.size());
        if(split=="train") {
            if(scoring) throw std::runtime_error("training after held data");
            trained_one=true;
            trained.reset_history();
            for(auto& frame:frames) for(int l=0;l<40;++l)
                trained.observe(l,frame[l],{});
            continue;
        }
        if(!trained_one) throw std::runtime_error("no training prompts");
        if(!scoring) trained.freeze();
        scoring=true;
        if(seed>=1000) {
            // Keep each layer's Top-8 distribution intact, but break the
            // association to both neighboring layers and previous frames.
            for(int l=0;l<40;++l) {
                std::vector<Ids> column;
                for(auto& frame:frames) column.push_back(frame[l]);
                std::shuffle(column.begin(),column.end(),rng);
                for(int i=0;i<count;++i) frames[i][l]=column[i];
            }
        } else if(seed) std::shuffle(frames.begin(),frames.end(),rng);
        if(!seed && split=="dev") timer.push_back(frames);
        Predictor p=trained;
        std::vector<Record> records;
        records.reserve(40*count);
        for(auto& frame:frames) for(int l=0;l<40;++l) {
            Decision d=p.predict(l);
            auto& r=records.emplace_back();
            for(int m=0;m<methods;++m) std::copy_n(d.pick[m].ids.begin(),k,r.ids[m]);
            for(int j=0;j<k;++j) r.provider[j]=d.provider[r.ids[tage][j]];
            r.support=uint8_t(d.support);
            r.selected=uint8_t(d.chosen);
            p.observe(l,frame[l],d);
        }
        write(out/(name+".ids"),frames);
        write(out/(name+".picks"),records);
    }
    if(!manifest.eof() || !scoring) throw std::runtime_error("incomplete manifest");
    if(!seed) {
        if(timer.empty()) throw std::runtime_error("missing timing set");
        std::ofstream times(out/"time.csv");
        times<<"method,pass,predict_ns,observe_ns,checksum\n";
        for(int pass=0;pass<3;++pass) for(int j=0;j<methods;++j) {
            Method m=Method((j+pass)%methods);
            for(const auto& sequence:timer) {
              Predictor p=trained;
              for(const auto& frame:sequence) {
                Clock::duration a{},b{};
                unsigned total=0;
                for(int l=0;l<40;++l) {
                    auto t=Clock::now();
                    Decision d=p.predict(l,m);
                    auto u=Clock::now();
                    p.observe(l,frame[l],d,m);
                    auto v=Clock::now();
                    for(int pos=0;pos<k;++pos) total+=d.pick[m].ids[pos];
                    a+=u-t;
                    b+=v-u;
                }
                using Ns=std::chrono::duration<double,std::nano>;
                times<<names[m]<<','<<pass<<','<<Ns(a).count()/40<<','<<Ns(b).count()/40<<','<<total<<'\n';
              }
            }
        }
        times.close();
        if(!times) throw std::runtime_error("cannot write timing");
    }
    std::ofstream(out/"done")<<"ok\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
