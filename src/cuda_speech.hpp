#pragma once

#include "sampling.hpp"
#include <optional>

namespace fd3 {

// Weights survive reset. KV positions, repeat history and RNG are per request.
class CudaSpeech {
public:
    CudaSpeech(const Model&, uint32_t seed, Sampling = {}, std::span<const int> prompt = {},
               size_t positions = 12288, bool compact = false);
    ~CudaSpeech();
    static size_t budget(const Model&, size_t positions, bool compact = false);
    void reset(uint32_t, Sampling, std::span<const int>);
    void prefill(const Vec&);
    std::optional<Codes> sample(const Vec&);
    Vec feedback(const Codes&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fd3
