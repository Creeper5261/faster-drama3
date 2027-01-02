#pragma once
#include "model.hpp"
#include <atomic>
#include "kv_lease.hpp"

namespace fd3 {
class CudaBackbone {
public:
    static size_t budget(const Model&, size_t positions);
    CudaBackbone(const Model&, size_t positions, int cpu_layers, int slots, bool adaptive, bool prefetch, uint32_t flags);
    CudaBackbone(CudaBackbone& source, ShareWeights);
    ~CudaBackbone();
    std::span<float> idle_history();
    bool uses_ssd() const;
    double tune(unsigned op, const uint32_t* config);
    void rank_experts(std::span<const uint32_t> counts);
    class Activity {
        std::atomic<unsigned>& active;
    public:
        explicit Activity(std::atomic<unsigned>& n) : active(n) { ++active; }
        ~Activity() { --active; }
        Activity(const Activity&) = delete;
        Activity& operator=(const Activity&) = delete;
    };
    [[nodiscard]] Activity begin(std::ostream*);
    std::atomic<unsigned>& decoder_count();
    void dac_active(bool active);
    void lease(const std::array<float*,13>& tower);
    size_t prefix_floats(size_t rows) const;
    void save_prefix(std::span<float> dest);
    void restore_prefix(size_t rows, std::span<const float> src);
    std::vector<Vec> prefill(std::span<const Vec> inputs, bool use_hot=true);
    Vec step(Vec);
    void report(std::ostream&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
