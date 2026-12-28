#pragma once
#include "model.hpp"
#include <deque>
#include <random>

namespace fd3 {
enum class Mode { standard, argmax, ras };
struct Sampling {
    Mode mode = Mode::standard;
    float temperature = .7f;
    int top_k = 30;
    float top_p = .7f;
    float epsilon = -1; // select the mode's default
    Sampling resolved() const;
};

class Sampler {
public:
    Sampler(uint32_t seed, Sampling options);
    void observe(int id);
    void trace(bool enable) { tracing_ = enable; }
    void flush(std::ostream&, size_t frame);
    int semantic(const Vec& logits); // column zero is EOS
    int residual(const Vec& logits);
private:
    friend struct DraftProbe;
    int draw(const Vec&, float temperature, int k, float p, float epsilon, size_t legal);
    std::mt19937 rng_;
    std::deque<int> recent_;
    Sampling options_;
    struct Decision {
        uint64_t logits, order, eligible;
        int kept, winner;
    };
    bool tracing_ = false;
    std::vector<Decision> decisions_;
};
}
