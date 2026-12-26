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
    int semantic(const Vec& logits); // column zero is EOS
    int residual(const Vec& logits);
private:
    int draw(const Vec&, float temperature, int k, float p, float epsilon, size_t legal);
    std::mt19937 rng_;
    std::deque<int> recent_;
    Sampling options_;
};
}
