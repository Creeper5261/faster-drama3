#include "session.hpp"
#include "backbone.hpp"
#include "dac.hpp"
#include "speech.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace fd3 {
Finish generate(const Model& model, const Request& request, const Sink& sink, std::ostream* trace) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now()-start).count(); };
    auto& ids = request.prompt;
    if (ids.empty() || ids.size() > 8192 || request.max_frames == 0 || request.max_frames > 4096)
        throw std::invalid_argument("expected 1..8192 prompt rows and 1..4096 generated frames");
    if (trace) {
        *trace << std::setprecision(9) << "request " << request.seed << ' ' << request.max_frames;
        const auto& s = request.sampling;
        *trace << ' ' << static_cast<int>(s.mode) << ' ' << s.temperature << ' ' << s.top_k
               << ' ' << s.top_p << ' ' << s.epsilon << "\nprompt";
        for (auto id : ids) *trace << ' ' << id;
        *trace << '\n';
    }
    Backbone backbone(model, trace);
    Speech speech(model, request.seed, request.sampling, ids);
    Dac dac(model);
    const auto& tokens = model["model.language_model.embed_tokens.weight"];
    Vec hidden;
    for (size_t i = 0; i < ids.size(); ++i) {
        hidden = backbone.step(tokens.row(ids[i]));
        if (i+1 < ids.size()) speech.prefill(hidden);
    }
    if (trace) {
        *trace << "prefill " << ids.size() << ' ' << hidden.size() << ' ' << elapsed() << "\nhidden";
        for (float z : hidden) *trace << ' ' << z;
        *trace << std::endl;
    }
    std::vector<Codes> pending;
    auto emit = [&] {
        if (pending.empty()) return true;
        auto pcm = dac.decode(pending);
        pending.clear();
        std::vector<int16_t> data(pcm.size());
        for (size_t i = 0; i < pcm.size(); ++i) {
            if (!std::isfinite(pcm[i])) throw std::runtime_error("nonfinite PCM");
            data[i] = static_cast<int16_t>(std::lround(std::clamp(pcm[i], -1.f, 1.f)*32767));
        }
        if (trace) *trace << "pcm " << data.size() << ' ' << elapsed() << std::endl;
        return sink(data);
    };
    Codes last{};
    Finish finish = Finish::limit;
    for (size_t i = 0; i < request.max_frames; ++i) {
        if (i) hidden = backbone.step(speech.feedback(last));
        auto frame = speech.sample(hidden);
        if (!frame) {
            finish = Finish::eos;
            break;
        }
        if (trace) {
            *trace << "frame " << i;
            for (auto c : *frame) *trace << ' ' << c;
            *trace << ' ' << elapsed() << std::endl;
        }
        last = *frame;
        pending.push_back(last);
        if ((i == 0 || pending.size() == 8) && !emit()) return Finish::cancelled;
    }
    return emit() ? finish : Finish::cancelled;
}
}
