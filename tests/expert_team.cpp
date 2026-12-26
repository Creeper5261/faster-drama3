#include "expert_team.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

// Reuse stack-backed jobs of different lengths, including one tile and
// no tiles, without requiring the operating system to wake every worker.
int main() {
    for (unsigned n : {1u, 2u, 8u}) {
        fd3::ExpertTeam team(n);
        std::array<std::atomic<int>, 129> counts{};
        std::array<int, 129> expected{};
        for (int pass=0; pass<1000; ++pass) {
            if (pass == 250) team.resize(0);
            if (pass == 500) team.resize(3);
            if (pass == 750) team.resize(n);
            const unsigned want = pass < 250 || pass >= 750 ? n : (pass < 500 ? 1u : 3u);
            if (team.size() != want) throw std::runtime_error("incorrect worker count");
            const int size = (pass * 17) % 130;
            if (pass == 200) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            team.run(size, [&](int i) noexcept {
                counts[i].fetch_add(pass+1, std::memory_order_relaxed);
            });
            for (int i=0; i<129; ++i) {
                if (i < size) expected[i] += pass+1;
                if (counts[i].load(std::memory_order_relaxed) != expected[i])
                    throw std::runtime_error("missing, late or duplicated expert tile");
            }
        }
    }
}
