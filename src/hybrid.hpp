#pragma once
#include "session.hpp"
#include "prefix_cache.hpp"
#include "placement.hpp"
#include "../include/fd3.h"
#include <mutex>
namespace fd3 {
// One bounded stream per model handle. CPU-only builds keep the same public ABI.
struct Hybrid {
    struct State;
    std::unique_ptr<State> state;
    void warmup_icl(const Model&,std::span<const int> header,bool prefault);
    double tune(unsigned op, const uint32_t* config);
    void rank_experts(std::span<const uint32_t> counts);
    std::shared_ptr<PrefixCache> prefixes = std::make_shared<PrefixCache>();
    int cpu, slots;
    size_t mib, fixed_context=0, session_limit=0;
    struct ReferenceEncoder;
    std::shared_ptr<ReferenceEncoder> encoder;
    bool stream_reference=false;
    size_t reference_bytes=0;
    std::vector<Codes> encode_reference(const Model&,std::span<const float>);
    static std::unique_ptr<Hybrid> automatic(const Model&, fd3_cuda_plan&, uint32_t feedback);
    bool compact;
    uint32_t flags;
    bool invalid=false;
    static uint32_t sibling_mib(uint32_t positions);
    Hybrid(Hybrid& source, ShareWeights, fd3_cuda_pressure* pressure=nullptr);
    Hybrid(int prefix, int capacity, size_t budget, bool compact, uint32_t scheduling=0);
    ~Hybrid();
    Finish run(const Model&, const Request&, const Sink&, std::ostream*);
private:
    PoolCost cost{};
    std::vector<uint32_t> expert_profile;
};
}
