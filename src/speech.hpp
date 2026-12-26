#pragma once

#include "sampling.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace fd3 {

// One instance per utterance. Model storage must outlive the session.
class Speech {
public:
    Speech(const Model& model, uint32_t seed, Sampling options = {}, std::span<const int> prompt = {});
    // Feed all prompt positions except the last. sample() consumes that position.
    void prefill(const Vec& normalized_hidden, std::span<const Codes> pair = {});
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
    void tower(Vec hidden, Codes* codes, std::span<const Codes> pair = {});
    const Tensor *tokens_, *semantic_, *books_;
    std::array<Layer, 13> layers_;
    Sampler sampler_;
    std::optional<Codes> previous_;
};

} // namespace fd3
