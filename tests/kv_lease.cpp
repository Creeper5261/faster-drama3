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
    // Partial last band. A shorter request reuses still-valid weights,
    // a longer prompt invalidates exactly the overwritten tail.
    KvLease lease;
    lease.limit=1024;
    lease.table.fill(-1);
    for (int i=0;i<27;++i) lease.ranked.push_back({i,nullptr});
    int writes=0;
    auto load=[&](const auto&) { ++writes; };
    lease.resize(31,80,load);
    lease.resize(60,80,load);
    if (writes!=27 || lease.deadline()!=160) return 5;
    lease.resize(200,80,load);
    if (writes!=27 || lease.active!=23 || lease.table[23]!=-1 || lease.deadline()!=592) return 6;
    lease.resize(29,80,load);
    if (writes!=31 || lease.table[26]!=106 || lease.deadline()!=160) return 7;
}
