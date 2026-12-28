#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace fd3 {
// One contiguous pool, with offsets in experts. All layers see the same
// calibration frames, so raw counts are comparable. Prefer breadth on ties.
using HotOffsets = std::array<int,41>;

template<class Count>
HotOffsets hot_offsets(int mean, Count frequency) {
    struct Candidate { std::uint64_t calls; int layer, rank; };
    std::vector<Candidate> candidates;
    candidates.reserve(40*256);
    for (int i=0;i<40;++i) {
        std::array<std::uint64_t,256> counts;
        for (int j=0;j<256;++j) counts[j]=frequency(i,j);
        std::sort(counts.rbegin(),counts.rend());
        for (int j=0;j<256;++j) candidates.push_back({counts[j],i,j});
    }
    auto end=candidates.begin()+40*mean;
    if (end!=candidates.end())
        std::nth_element(candidates.begin(),end,candidates.end(),[](auto a,auto b) {
            if (a.calls!=b.calls) return a.calls>b.calls;
            if (a.rank!=b.rank) return a.rank<b.rank;
            return a.layer<b.layer;
        });
    HotOffsets offsets{};
    for (auto it=candidates.begin();it!=end;++it) ++offsets[it->layer+1];
    for (int i=0;i<40;++i) offsets[i+1]+=offsets[i];
    return offsets;
}
// Place the entire shortfall in one contiguous group. A quarter of the
// layers participate so a missing slot costs at most four slots locally.
// Minimize calibration calls sent to the host and break ties by layer ID.
template<class Count>
HotOffsets grouped_offsets(int mean, Count frequency) {
    if (mean<192 || mean>256) throw std::invalid_argument("invalid resident group capacity");
    constexpr int span=10;
    int missing=4*(256-mean);
    std::array<std::uint64_t,41> prefix{};
    for (int i=0;i<40;++i) {
        std::array<std::uint32_t,256> scores{};
        for (int j=0;j<256;++j) scores[j]=frequency(i,j);
        std::sort(scores.begin(),scores.end());
        prefix[i+1]=prefix[i];
        for (int j=0;j<missing;++j) prefix[i+1]+=scores[j];
    }
    int start=0;
    for (int i=1;i<=40-span;++i)
        if (prefix[i+span]-prefix[i]<prefix[start+span]-prefix[start]) start=i;
    HotOffsets offsets{};
    for (int i=0;i<40;++i)
        offsets[i+1]=offsets[i]+256-((i>=start && i<start+span) ? missing : 0);
    return offsets;
}

}
