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
    class Activity {
        std::atomic<unsigned>& active;
    public:
        explicit Activity(std::atomic<unsigned>& n) : active(n) { ++active; }
        ~Activity() { --active; }
        Activity(const Activity&) = delete;
        Activity& operator=(const Activity&) = delete;
    };
    [[nodiscard]] Activity begin(std::ostream*);
    void audio_pending(bool active);
    void lease(const std::array<float*,13>& tower);
    void save_prefix();
    void restore_prefix();
    std::vector<Vec> prefill(std::span<const Vec> inputs, bool use_hot=true);
    Vec step(Vec);
    void report(std::ostream&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
