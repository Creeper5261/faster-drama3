#pragma once
#include "cuda_backbone.hpp"
#include "cuda_speech.hpp"
#include <optional>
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
    static constexpr int repeat=-2, stale=-3;
    Vec semantic, residual;
    std::optional<Sampler> next_rng;
    // Snapshot only the head pair available before the tail worker starts.
    void snapshot(const Vec& head,const Sampler& sampler) {
        residual=head;
        next_rng=sampler;
        next_rng->trace(false);
    }
    Codes forecast(Codes last) {
        if (!next_rng) throw std::logic_error("no draft sampler");
        static const Vec dummy(4096,0.f);
        for (int k=2;k<10;++k) next_rng->residual(dummy);
        int c0=next_rng->semantic(semantic)-1;
        // EOS has no feedback embedding. Use a real code as the fallback.
        if (c0>=0) last[0]=c0;
        last[1]=next_rng->residual(residual);
        next_rng.reset();
        return last;
    }
    void end(CudaBackbone& backbone,size_t frame) {
        if (tentative.empty()) return;
        if (percent>=-1 || attempts.back().frame!=frame)
            throw std::logic_error("unexpected termination during verification");
        backbone.resolve(false);
        tentative.clear();
    }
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
        if (percent==-1 || i+2>=limit || (percent>=0 && i+1>=oracle.size())) {
            hidden=backbone.step(std::move(next));
            return;
        }
        // Exactly one stratum per quarter of the attempts, rotating the
        // phase so the same frame isn't always the first rejection.
        Codes draft=percent==repeat ? actual : (percent==stale ? forecast(actual) : oracle[i+1]);
        const size_t n=attempts.size()+phase;
        if (percent>=0 && int(n%4)*25>=percent) {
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
