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
    // Encode one independent mono 44.1 kHz reference. Never touches a live decoder.
    static std::vector<Codes> encode(const Model&, std::span<const float>);
    Vec latent(const Codes& frame) const;
    Vec decode(const std::vector<Codes>& frames);

private:
    friend class CudaReference;
    struct Attention {
        size_t position = 0;
        std::deque<Vec> kv;
        Vec step(Vec qkv, size_t window = 128, std::span<const float> rotary = {});
    };
    struct Filter {
        Vec packed, bias, history;
    };

    const Model& model_;
    std::array<Attention, 8> attention_;
    std::unordered_map<std::string, Filter> filters_;

    const Tensor& weight(const std::string& name) const;
    void post(Vec& frame);
    void convnext(Vec& x, const std::string& name);
    Vec convolve(const Vec& x, const std::string& name, size_t channels,
                 size_t dilation = 1, size_t stride = 1, size_t hop = 1);
    void encode_transformer(Vec&, const std::string&, size_t layers, size_t window);
    std::vector<Codes> quantize(Vec&) const;
    void snake(Vec& x, const std::string& name) const;
};

} // namespace fd3
