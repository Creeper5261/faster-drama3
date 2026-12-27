#pragma once
#include "model.hpp"
#include "kv_lease.hpp"
#include "dispatch.hpp"

struct CUstream_st;
struct CUevent_st;
namespace fd3 {
class ExpertTeam;
// Single-stream executor. The mapped model must outlive this object.
// CPU and GPU always consume the eight selected IDs in router order.
class Experts {
public:
    static constexpr size_t max_prompt_pairs = 32*8;
    Experts(const Model&, int cpu_layers, int slots, bool adaptive, uint32_t flags);
    Experts(Experts& source, ShareWeights);
    ~Experts();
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
#ifdef FD3_PAIR_LAB
    void capture_pair(int layer,int n, const float* logits, const float* inputs, CUstream_st*,
                      const unsigned char* next, int bytes);
    void add_pair(int layer,int n, const float* inputs, const int* ids, const float* probs, float* residuals,
                  CUstream_st*, Timing*);
#endif
    void resize_team(unsigned active);
#ifdef FD3_PREFETCH_LAB
    void await_route(int layer, CUevent_st* ready);
#endif
    void plan(int position, std::ostream* trace, Dispatch&);
    void dac_active(bool active);
    int borrow(const KvLease::Pages&,int limit,int position,std::ostream*);
    int release(int position,std::ostream*);
    void freeze_hot();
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
        const float* run(ExpertTeam&, const unsigned char* const* weights, int count, const float* inputs,
                         const int* ids, const float* probs, float* residuals, const int* slots=nullptr);
    };
    static void merge(const std::array<const float*,8>& rows,const float* probs,float* residual);
    static void host_split(ExpertTeam&, const unsigned char* const* weights, const float* input, const int* ids,
                           unsigned mask, float* outputs);
    static void host(ExpertTeam&, const unsigned char* const* weights, const unsigned char* bank, const float* input,
                     const int* ids, const float* probs, float* residual);
};
} // namespace fd3
