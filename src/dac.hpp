#pragma once
#include "model.hpp"
#include <array>
#include <deque>
#include <string>
#include <unordered_map>

namespace fd3 {

// One continuous stream. The read-only model must outlive the decoder.
class Dac {
public:
    explicit Dac(const Model& model) : model_(model) {}
    Vec latent(const Codes& frame) const;
    Vec decode(const std::vector<Codes>& frames);

private:
    struct Attention {
        size_t position = 0;
        std::deque<Vec> kv;
        Vec step(Vec qkv);
    };
    struct Filter {
        Vec packed, bias, history;
    };

    const Model& model_;
    std::array<Attention, 8> attention_;
    std::unordered_map<std::string, Filter> filters_;

    const Tensor& weight(const std::string& name) const;
    void post(Vec& frame);
    void upsample_block(Vec& x, const std::string& name);
    Vec convolve(const Vec& x, const std::string& name, size_t channels,
                 size_t dilation = 1, size_t stride = 1);
    void snake(Vec& x, const std::string& name) const;
};

} // namespace fd3
