#pragma once

#include "model.hpp"
#include <array>
#include <cstddef>
#include <iosfwd>
#include <string>

namespace fd3 {

// One causal stream. The model and optional trace must outlive the stream.
class Backbone {
public:
    explicit Backbone(const Model& model, std::ostream* trace = nullptr);
    Vec step(Vec embedding);

private:
    struct Layer {
        std::string prefix;
        Vec input_scale, post_scale, shared_gate;
        // Full attention stores [time, 2, 256] keys and values.
        Vec keys, values, q_scale, k_scale;
        // Delta layers store [32, 128, 128] recurrent matrices.
        std::array<Vec, 4> history;
        Vec state, filter, rate, bias, delta_scale;
    };
    Vec attention(Layer& layer, const Vec& input);
    Vec recurrent(Layer& layer, const Vec& input);
    void mixture(std::size_t index, const Vec& input, Vec& residual);

    const Model& model_;
    std::ostream* trace_;
    std::size_t position_ = 0;
    std::array<Layer, 40> layers_;
    Vec output_scale_;
};

} // namespace fd3
