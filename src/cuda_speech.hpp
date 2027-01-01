#pragma once

#include "sampling.hpp"
#include <optional>
#include <array>

namespace fd3 {

// Weights survive reset. KV positions, repeat history and RNG are per request.
class CudaSpeech {
public:
    CudaSpeech(const Model&, uint32_t seed, Sampling = {}, std::span<const int> prompt = {},
               size_t positions = 12288, bool compact = false);
    CudaSpeech(CudaSpeech& source, ShareWeights);
    ~CudaSpeech();
    static size_t budget(const Model&, size_t positions, bool compact = false);
    void reset(uint32_t, Sampling, std::span<const int>);
    Sampler& sampler();
#ifdef FD3_NUMERIC_TRACE
    void dump_numeric(std::ostream&, size_t frame);
#endif
    void prefill(const Vec&, std::span<const Codes> pair = {});
    void prefill_batch(std::span<const Vec>, std::span<const Codes> audio = {});
    std::array<float*,13> kv_pages() const;
    size_t prefix_floats(size_t rows) const;
    void save_prefix(std::span<float> dest);
    void restore_prefix(size_t rows, std::span<const float> src);
    // Only C0 and C1 are valid until finish_frame. EOS needs no continuation.
    std::optional<Codes> begin_frame(const Vec&);
    Codes finish_frame();
    std::optional<Codes> sample(const Vec&);
    Vec feedback(const Codes&) const;
private:
    int device_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fd3
