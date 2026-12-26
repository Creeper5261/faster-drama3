#pragma once
#include "cuda_backbone.hpp"
#include "cuda_speech.hpp"
#include <stdexcept>
#include <utility>

// Private to the benchmark. Only proposals see the oracle. No interception
// of router, sampler, RNG, EOS, residual history or packet delivery.
namespace fd3::pair_lab {
struct Attempt {
    size_t frame;
    int c0,c1;
    bool hit=false;
};

struct Trial {
    std::span<const Codes> oracle;
    int percent;
    unsigned phase;
    std::vector<Attempt> attempts;
    std::vector<Codes> frames;
    Vec tentative;
    // Offline predictor input. Serial diagnostics only, never a live lookahead.
    bool capture=false;
    Vec teacher;
    void record(const Vec& v) { teacher.insert(teacher.end(),v.begin(),v.end()); }

    Trial(std::span<const Codes> expected,int rate,unsigned offset)
        : oracle(expected),percent(rate),phase(offset) {
        attempts.reserve(expected.size());
        frames.reserve(expected.size());
    }

    // Called after begin_frame(i), before any unverified hidden vector
    // could reach the Tower. The previous tail is already committed.
    void advance(CudaBackbone& backbone,const CudaSpeech& speech,size_t i,
                 const Codes& actual,Vec next,Vec& hidden,size_t limit) {
        if (!tentative.empty()) {
            auto& a=attempts.back();
            if (a.frame!=i) throw std::logic_error("skipped the verification point");
            a.hit=a.c0==actual[0] && a.c1==actual[1];
            backbone.resolve(a.hit);
            if (a.hit) {
                hidden=std::exchange(tentative,{});
                return;
            }
            tentative.clear();
        }
        if (percent<0 || i+2>=limit || i+1>=oracle.size()) {
            hidden=backbone.step(std::move(next));
            return;
        }
        // Exactly one stratum per quarter of the attempts, rotating the
        // phase so the same frame isn't always the first rejection.
        Codes draft=oracle[i+1];
        const size_t n=attempts.size()+phase;
        if (int(n%4)*25>=percent) {
            // Alternate C0-only and C1-only failure, including ring wrap.
            int& changed=draft[(n/4+n)%2];
            changed=(changed+1)%4096;
        }
        attempts.push_back({i+1,draft[0],draft[1]});
        auto rows=backbone.propose(next,speech.feedback(draft));
        hidden=std::move(rows[0]);
        tentative=std::move(rows[1]);
    }
};

inline thread_local Trial* current=nullptr;
} // namespace fd3::pair_lab
