#pragma once

#include "model.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <random>

namespace fd3 {

// One instance per utterance. Model storage must outlive the session.
class Speech {
public:
    Speech(const Model& model, std::uint64_t seed);
    // Feed all prompt positions except the last. sample() consumes that position.
    void prefill(const Vec& normalized_hidden);
    std::optional<Codes> sample(const Vec& normalized_hidden);
    Vec feedback(const Codes& codes) const;

private:
    struct Layer {
        const Tensor *embedding, *mix, *qkv, *output, *gate, *up, *down, *head;
        Vec embedding_scale, hidden_scale, attention_scale, query_scale, key_scale,
            ffn_scale, final_scale;
        Vec cache;
        Vec attend(Vec packed);
    };
    void tower(Vec hidden, Codes* codes);
    const Tensor *tokens_, *semantic_, *books_;
    std::array<Layer, 13> layers_;
    std::mt19937 rng_;
    std::deque<int> recent_;
    std::optional<Codes> previous_;
};

} // namespace fd3
