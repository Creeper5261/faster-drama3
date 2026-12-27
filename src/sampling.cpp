#ifdef FD3_ROUTE_LAB
#include "lab.hpp"
#endif
#include "sampling.hpp"
#include "decision_trace.hpp"
#include <ostream>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace fd3 {
Sampling Sampling::resolved() const {
    auto opt = *this;
    bool standard = mode == Mode::standard;
    if (epsilon == -1) opt.epsilon = standard ? 0.f : .001f;
    if (!std::isfinite(temperature) || !std::isfinite(top_p) ||
        !(opt.epsilon >= 0 && opt.epsilon < 1) ||
        (standard && (top_k < 1 || opt.epsilon != 0)))
        throw std::invalid_argument("invalid sampling parameters");
    return opt;
}

Sampler::Sampler(uint32_t seed, Sampling opt) : rng_(seed), options_(opt.resolved()) {}

// Match CPU exponential sampling's high-word-first MT stream and 53-bit uniforms.
// Even masked ranks consume noise, so pruning cannot shift the next head's draws.
int Sampler::draw(const Vec& logits, float temperature, int k, float p, float epsilon, size_t legal) {
    if (logits.empty() || !legal) throw std::invalid_argument("empty logits");
    std::vector<int> rank(logits.size());
    std::iota(rank.begin(), rank.end(), 0);
    Vec scaled(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        scaled[i] = logits[i] / std::max(temperature, 1e-5f);
        if (!std::isfinite(scaled[i])) throw std::runtime_error("invalid logits");
    }
    auto higher = [&](int a, int b) {
        return scaled[a] == scaled[b] ? a < b : scaled[a] > scaled[b];
    };
    size_t keep = k > 0 ? std::min(size_t(k),rank.size()) : rank.size();
    if (keep < rank.size()) {
        std::partial_sort(rank.begin(),rank.begin()+keep,rank.end(),higher);
        // Reference modes retain the best legal code even outside top-k.
        if (std::none_of(rank.begin(),rank.begin()+keep,[&](int i){return size_t(i)<legal;})) {
            std::sort(rank.begin()+keep,rank.end(),higher);
            keep = rank.size();
        }
    } else std::sort(rank.begin(),rank.end(),higher);
    float peak = scaled[rank.front()];
    double total = 0;
    for (int id : rank) total += std::exp(scaled[id] - peak);
    double cumulative = 0;
    float best = -1, legal_peak = 0;
    Signature order, eligible;
    int kept = 0;
    int winner = -1;
    for (size_t i = 0; i < keep; ++i) {
        const uint64_t hi = rng_();
        const uint64_t bits = (hi << 32) | rng_();
        double u = (bits & ((1ull << 53) - 1)) * 0x1p-53;
        int id = rank[i];
        if (tracing_) order.append(id);
        float prob = static_cast<float>(std::exp(scaled[id] - peak) / total);
        cumulative += prob;
        if (static_cast<size_t>(id) >= legal) continue;
        // Filter in the full vocabulary, always keeping the best legal column.
        if (winner < 0) legal_peak = scaled[id];
        else if ((k > 0 && i >= static_cast<size_t>(k)) ||
                 (p < 1.f && static_cast<float>(cumulative) > p) || prob < epsilon) continue;
        if (tracing_) { eligible.append(id); ++kept; }
        float noise = static_cast<float>(-std::log1p(-u));
        float score = std::exp(scaled[id] - legal_peak) / noise;
        if (winner < 0 || score > best) {
            winner = id;
            best = score;
        }
    }
    rng_.discard(2*(rank.size()-keep));
    if (tracing_) decisions_.push_back({signature(logits), order.bits, eligible.bits, kept, winner});
    return winner;
}

// Called on the request thread after the pipelined Tower tail has joined.
// Entries 0 and 1 are C0 and its retry. Entries 2..10 are C1..C9.
void Sampler::flush(std::ostream& out, size_t frame) {
    int draw = 0;
    for (auto d : decisions_)
        out << "draw " << frame << ' ' << draw++ << ' ' << d.logits << ' ' << d.order
            << ' ' << d.eligible << ' ' << d.kept << ' ' << d.winner << '\n';
    decisions_.clear();
}

void Sampler::observe(int id) {
    recent_.push_back(id);
    if (recent_.size() > 16) recent_.pop_front();
}

int Sampler::semantic(const Vec& logits) {
    const auto& s = options_;
    int first = draw(logits, s.temperature, s.top_k, s.top_p, s.epsilon, logits.size());
    bool repeated = (first != 0 || s.mode != Mode::standard) &&
        std::find(recent_.begin(), recent_.end(), first) != recent_.end();
    int chosen = first;
    if (repeated || tracing_) {
        int retry = s.mode == Mode::argmax
            ? static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin())
            : draw(logits, 1.f, 30, .95f, 0.f, logits.size());
        if (tracing_ && s.mode == Mode::argmax) {
            Signature only;
            only.append(retry);
            decisions_.push_back({decisions_.back().logits, only.bits, only.bits, 1, retry});
        }
        if (repeated) chosen = retry;
    } else if (s.mode != Mode::argmax) {
        // draw consumes two MT words per column, including masked ranks.
        // Reserve the unused retry's entire stream before sampling C1.
        rng_.discard(2 * logits.size());
    }
#ifdef FD3_ROUTE_LAB
    chosen = lab::feedback(true, chosen, logits);
#endif
    observe(chosen);
    return chosen;
}

int Sampler::residual(const Vec& logits) {
    const auto& s = options_;
    int choice = draw(logits, s.temperature, s.top_k, s.top_p, 0,
                s.mode == Mode::standard ? logits.size() : 1024);
#ifdef FD3_ROUTE_LAB
    choice = lab::feedback(false, choice, logits);
#endif
    return choice;
}
}
