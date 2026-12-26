#include "../src/kv_lease.hpp"

int main() {
    using fd3::KvLease;
    for (int n:{512,896,1024,2048,12288}) {
        KvLease lease;
        lease.limit=n;
        lease.table.fill(-1);
        lease.table[0]=0;
        for (int i=1;i<=n/KvLease::rows*KvLease::banks;++i) lease.ranked.push_back({i,nullptr});
        int writes=0;
        for (int begin:{23,31,n-2,30}) {
            for (int pos=begin;pos<n;++pos) {
                int old=lease.active, before=writes;
                if (pos==begin || pos==lease.deadline())
                    lease.resize(pos,40,[&](const auto&) { ++writes; });
                if (pos>begin && writes!=before) return 1;
                if (writes-before!=std::max(0,lease.active-old)) return 2;
                if (pos>=lease.deadline() || lease.table[0]!=0) return 3;
                for (int i=0;i<int(lease.ranked.size());++i) {
                    bool safe=n-(i/KvLease::banks+1)*KvLease::rows>pos;
                    if (lease.table[1+i]!=(safe ? 40+i : -1)) return 4;
                }
            }
        }
    }
}
