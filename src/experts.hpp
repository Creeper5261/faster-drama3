#pragma once
#include "model.hpp"
#include "kv_lease.hpp"
#include "dispatch.hpp"

struct CUstream_st;
struct CUevent_st;
namespace fd3 {
class ExpertTeam;

// Both GGUF layouts use 256 activations per input block. Q8_0
// carries eight separate 32-weight groups at that granularity.
template<bool q8>
inline constexpr size_t expert_block = q8 ? 8*34 : 144;
constexpr size_t expert_projection(bool q8) {
    return 4096 * (q8 ? expert_block<true> : expert_block<false>);
}

// An optional packed row covers all three projections of one expert.
struct HostWeights {
    using Byte = unsigned char;
    const Byte* const* planes;
    bool q8;
    const Byte* const* rows = nullptr;
    const Byte* get(int id, int part) const {
        const size_t bytes = expert_projection(q8);
        return rows ? rows[id] + part * bytes : planes[part] + id * bytes;
    }
};
// Single-stream executor. The mapped model must outlive this object.
// CPU and GPU always consume the eight selected IDs in router order.
class Experts {
public:
    static constexpr int prompt_limit = 48;
    static constexpr size_t max_prompt_pairs = prompt_limit*8;
    Experts(const Model&, int cpu_layers, int slots, bool adaptive, uint32_t flags);
    Experts(Experts& source, ShareWeights);
    ~Experts();
    bool uses_ssd() const;
    double tune(unsigned op, const uint32_t* config);
    void rank_experts(std::span<const uint32_t> counts);
    static size_t budget(const Model&, int cpu_layers, int slots);
    // Wall time visible to the dispatch thread. Device work can overlap
    // host_ms. join_ms measures only the uncovered tail of that work.
    struct Timing {
        double enqueue_ms=0, host_ms=0, join_ms=0;
        uint64_t hits=0;
    };
    void add(int layer, const float* input, const int* ids, const float* probs, float* residual,
             CUstream_st* upstream=nullptr, Timing* timing=nullptr);
    // Append the resident branch to a single-row Backbone graph.
    void capture(int layer, const float* logits, const float* input, const Dispatch*, CUstream_st* stream,
                 const unsigned char* next, int bytes);
    void resize_team(unsigned active, bool prefill);
    bool wide_prefill() const;
    void plan(int position, std::ostream* trace, Dispatch&);
    void dac_active(bool active);
    int borrow(const KvLease::Pages&,int limit,int position,std::ostream*);
    int release(int position,std::ostream*);
    void freeze_hot();
    bool frozen() const;
    bool mixed_prefix() const;
    bool resident(int layer) const;
    // Copy the frozen table once. The bank itself belongs to the shared model.
    struct ResidentBank { const unsigned char* data; bool q8; };
    struct SharedOutput { const float* gate; float* values; };
    ResidentBank resident_bank(int* table, CUstream_st*);
    static constexpr int group_words=3200; // float words per (session, rank)
    static void capture_group(ResidentBank bank, const int* table, int count,
                              const float* logits, const float* input, float* residual,
                              float* workspace, CUstream_st*, bool paired, unsigned* stats, SharedOutput);
    void capture_resident(int layer, const float* logits, const float* input,
                          float* residual, float* destination, CUstream_st*, SharedOutput,
                          const unsigned char* down, const float* activation);
    void resident_prompt(int layer, int count, const float* logits, const float* input,
                         float* residual, CUstream_st*, SharedOutput);
    void batch(int layer, int count, const float* inputs, const int* ids, const float* probs,
               float* residuals, const float* device_inputs, Timing* timing=nullptr);
    void report(std::ostream&) const;

private:
    static const char* activation_report();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    static std::unique_ptr<unsigned char[]> prepare(const unsigned char* const*);
    // One scratch area per executor. With a slot map, only the missing
    // ranks of the returned array are valid, until the next batch.
    struct HostBatch {
        struct Buffers;
        std::unique_ptr<Buffers> buffers;
        HostBatch();
        ~HostBatch();
        const float* run(ExpertTeam&, HostWeights weights, int count, const float* inputs,
                         const int* ids, const float* probs, float* residuals, const int* slots=nullptr);
    };
    static void merge(const std::array<const float*,8>& rows,const float* probs,float* residual);
    static void host_split(ExpertTeam&, HostWeights weights, const float* input, const int* ids,
                           unsigned mask, float* outputs);
    static void host(ExpertTeam&, HostWeights weights, const unsigned char* bank, const float* input,
                     const int* ids, const float* probs, float* residual);
};
} // namespace fd3
