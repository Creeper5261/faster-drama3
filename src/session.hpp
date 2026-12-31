#pragma once
#include "sampling.hpp"
#include <functional>

namespace fd3 {
enum class Finish { eos, limit, cancelled };
using Sink = std::function<bool(std::span<const int16_t>)>;
struct Request {
    std::vector<int> prompt;
    uint32_t seed;
    size_t max_frames;
    Sampling sampling{};
    std::vector<Codes> audio{};
    size_t prefix_rows=0; // Only the tokenizer can identify a reusable user header.
    std::vector<Codes>* capture=nullptr;
};
Finish generate(const Model&, const Request&, const Sink&, std::ostream* trace = nullptr);
}
