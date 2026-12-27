#pragma once
#include "cuda_backbone.hpp"
#include "cuda_speech.hpp"
#include <algorithm>
#include <chrono>
#include <optional>
#include <stdexcept>

// Private to the benchmark. Only proposals see the oracle. No interception
// of router, sampler, RNG, EOS, residual history or packet delivery.
namespace fd3::pair_lab {
struct Attempt {
    size_t frame;
    int c0,c1;
    bool hit=false;
};

struct Window {
    size_t anchor;
    int count, accepted=0;
    double draft_ms=0, verify_ms=0;
};

struct Trial {
    std::span<const Codes> oracle;
    int percent;
    unsigned phase;
    std::vector<Attempt> attempts;
    std::vector<Codes> frames;
    int depth;
    std::vector<Window> windows;
    std::vector<Vec> tentative;
    std::vector<Attempt> drafts;
    static constexpr int repeat=-2, stale=-3, gated=-4;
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
        return last;
    }
    void end(CudaBackbone& backbone,size_t frame) {
        if (tentative.empty()) return;
        auto& w=windows.back();
        if (percent>=-1 || drafts[w.accepted].frame!=frame)
            throw std::logic_error("unexpected termination during verification");
        attempts.push_back(drafts[w.accepted]);
        backbone.resolve(w.accepted);
        tentative.clear();
    }
    // Offline predictor input. Serial diagnostics only, never a live lookahead.
    bool capture=false, profile=false;
    Vec teacher;
    void record(const Vec& v) { teacher.insert(teacher.end(),v.begin(),v.end()); }

    Trial(std::span<const Codes> expected,int rate,unsigned offset,int lookahead)
        : oracle(rate>=0 ? expected : std::span<const Codes>{}),
          percent(rate),phase(offset),depth(lookahead) {
        if (depth<1 || depth>CudaBackbone::max_drafts)
            throw std::invalid_argument("draft depth");
        drafts.reserve(depth);
    }

    // Called after begin_frame(i), before any unverified hidden vector
    // could reach the Tower. The previous tail is already committed.
    void advance(CudaBackbone& backbone,const CudaSpeech& speech,size_t i,
                 const Codes& actual,Vec next,Vec& hidden,size_t limit) {
        if (!tentative.empty()) {
            auto& w=windows.back();
            auto a=drafts[w.accepted];
            if (a.frame!=i) throw std::logic_error("skipped the verification point");
            a.hit=a.c0==actual[0] && a.c1==actual[1];
            attempts.push_back(a);
            if (a.hit) hidden=std::move(tentative[++w.accepted]);
            if (!a.hit || w.accepted==w.count) {
                backbone.resolve(w.accepted);
                tentative.clear();
            }
            if (a.hit) return;
        }
        // The online path knows only the request's frame budget. Leave a
        // target sampling step for each proposed feedback embedding.
        size_t count=std::min<size_t>(depth,limit-i-2);
        if (percent>=0) {
            if (i>=oracle.size()) throw std::logic_error("short proposal source");
            count=std::min(count,oracle.size()-i-1);
        }
        if (percent==gated) {
            auto matches=[&](const Codes& old) {
                return old[0]==actual[0] && old[1]==actual[1];
            };
            if (frames.size()<2 || !matches(frames[i-1]) || !matches(frames[i-2]))
                count=0;
        }
        if (percent==-1 || !count) {
            hidden=backbone.step(std::move(next));
            return;
        }
        using Clock=std::chrono::steady_clock;
        auto start=profile ? Clock::now() : Clock::time_point{};
        std::array<Vec,CudaBackbone::max_drafts+1> rows;
        rows[0]=std::move(next);
        drafts.clear();
        // Rotate the first rejected position. At depth one keep the
        // original 0/25/50/75/100 interleaving for existing baselines.
        const size_t n=windows.size()+phase;
        for (size_t j=0;j<count;++j) {
            Codes draft=percent>=0 ? oracle[i+1+j] : (percent==stale ? forecast(actual) : actual);
            if (percent>=0 && int((n+j)%4)*25>=percent) {
                int& changed=draft[(n/4+n+j)%2];
                changed=(changed+1)%4096;
            }
            drafts.push_back({i+1+j,draft[0],draft[1]});
            rows[j+1]=speech.feedback(draft);
        }
        windows.push_back({i,int(count)});
        auto split=profile ? Clock::now() : Clock::time_point{};
        tentative=backbone.propose(std::span<const Vec>(rows).first(count+1));
        hidden=std::move(tentative[0]);
        if (profile) {
            using Ms=std::chrono::duration<double,std::milli>;
            windows.back().draft_ms=Ms(split-start).count();
            windows.back().verify_ms=Ms(Clock::now()-split).count();
        }
    }
};

inline thread_local Trial* current=nullptr;
} // namespace fd3::pair_lab
