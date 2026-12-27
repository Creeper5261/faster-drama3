// Replay a serial diagnostic captured by fd3-pair-lab (rounds=0, rate=-1).
// Each draft file contains one pair of float32 logit vectors (4097,4096)
// per transition. Row t must be produced from frames 0..t, to propose t+1.
#include "../trace_io.hpp"
#include "prompt_audio.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs=std::filesystem;
using namespace fd3;

struct Heads {
    Vec c0=Vec(4097), c1=Vec(4096);
    void read(std::istream& in) {
        for (auto* v : {&c0, &c1})
            if (!in.read(reinterpret_cast<char*>(v->data()), std::streamsize(v->size()*sizeof(float))))
                throw std::runtime_error("short logits record");
    }
    std::pair<int,int> sample(Sampler& sampler) const {
        int a=sampler.semantic(c0)-1;
        return {a, sampler.residual(c1)};
    }
};

int main(int argc,char** argv) try {
    if (argc<2) throw std::invalid_argument("expected SERIAL_DIR [DRAFT.f32...]");
    fs::path root=argv[1];
    const bench::Input input((root/"frames.fixed").string().c_str(),true);
    std::ifstream teacher(root/"teacher.f32",std::ios::binary);
    std::vector<std::ifstream> drafts;
    for (int i=2;i<argc;++i) drafts.emplace_back(argv[i],std::ios::binary);
    Sampler random(input.request.seed,{});
    for (int id:input.request.prompt) random.observe(prompt_history(id));
    if (input.reference.size()<2) throw std::invalid_argument("frame count");
    Heads heads;
    const Vec dummy(4096,0.f);
    for (size_t t=0;t<input.reference.size();++t) {
        if (t) {
            // The eight remaining residual heads each consume a fixed number of
            // draws. Neither their actual values nor their logits are needed.
            for (int j=2;j<10;++j) random.residual(dummy);
            std::cout<<t;
            for (auto& stream : drafts) {
                auto shadow=random;
                heads.read(stream);
                auto [a,b]=heads.sample(shadow);
                std::cout<<' '<<a<<' '<<b;
            }
        }
        teacher.seekg(2048*sizeof(float),std::ios::cur);
        heads.read(teacher);
        auto [a,b]=heads.sample(random);
        const auto& actual=input.reference[t];
        if (actual[0]!=a || actual[1]!=b)
            throw std::runtime_error("sampler diverged at frame "+std::to_string(t));
        if (t) std::cout<<'\n';
    }
    if (teacher.peek()!=EOF) throw std::invalid_argument("trailing reference");
    for (auto& in:drafts)
        if (in.peek()!=EOF) throw std::invalid_argument("trailing predictions");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
