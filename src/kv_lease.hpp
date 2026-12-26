#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace fd3 {
// Payloads are assigned from the highest addresses down. The first
// attention position not yet written is reserved for the next graph.
struct KvLease {
    static constexpr int rows=432, width=1024, banks=10+13;
    using Pages=std::array<float*,banks>;
    struct Entry { int key; unsigned char* address; };
    std::vector<Entry> ranked;
    std::array<int,40*256> table;
    int limit=0, active=0;

    int available(int position) const {
        return std::min(int(ranked.size()),std::max(0,limit-position-1)/rows*banks);
    }
    int deadline() const {
        return limit-((active+banks-1)/banks)*rows;
    }
    // Only a new prompt can grow the active prefix. During decoding the
    // suffix is returned before layer zero of the first overlapping row.
    template<class Upload>
    void resize(int position,int base,Upload upload) {
        int count=available(position);
        while (active>count) table[ranked[--active].key]=-1;
        while (active<count) {
            const auto& row=ranked[active];
            upload(row);
            table[row.key]=base+active;
            ++active;
        }
    }
};
} // namespace fd3
