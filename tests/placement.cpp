#include "hot_layout.hpp"
#include "placement.hpp"
#include <cstdlib>
#include <limits>

static void check(bool ok) {
    if (!ok) std::abort();
}

int main() {
    using namespace fd3;
    check(!PoolCost{10,3,5,1}.fit(100,0));
    check(!PoolCost{90,11,5,1}.fit(100,2));
    check(!PoolCost{101,0,5,1}.fit(100,2));
    check(!PoolCost{10,20,12,0}.fit(100,2));
    check(!PoolCost{10,std::numeric_limits<Bytes>::max(),3,1}.fit(100,3));
    auto zero=PoolCost{90,10,5,1}.fit(100,2);
    check(zero && zero->slots==0 && zero->total==100);
    auto one=PoolCost{90,10,5,3}.fit(105,2);
    check(one && one->slots==1 && one->total==105);
    auto three=PoolCost{90,10,5,3}.fit(112,2);
    check(three && three->slots==3 && three->total==111);
    auto full=PoolCost{90,10,5,3}.fit(std::numeric_limits<Bytes>::max(),1);
    check(full && full->slots==256 && full->total==860);
    // 512 positions, compact Tower, two Windows sessions. Keep byte
    // precision between the live probe and the next whole-MiB plan cap.
    constexpr Bytes mib=1u<<20;
    const PoolCost desktop{3474620960,206*mib,73864224,70778880};
    const auto paired=desktop.fit(10240*mib,2);
    check(paired && paired->slots==99 && (paired->total+mib-1)/mib==10206);
    const auto replay=[&](Bytes free, unsigned slots, Bytes cap) {
        const auto required=384*mib+desktop.sibling;
        auto next=free*mib>=required ? paired : desktop.retry(paired->total,2,required-free*mib);
        check(next && next->slots==slots && (next->total+mib-1)/mib==cap);
        const auto replan=desktop.fit(cap*mib,2);
        check(replan && replan->slots==slots);
    };
    replay(530,97,10071);
    replay(514,96,10003);
    replay(525,97,10071);
    replay(590,99,10206);
    replay(636,99,10206);
    const auto laptop=desktop.fit(4096*mib,2);
    check(laptop && laptop->slots==8);
    const auto reduced=desktop.retry(laptop->total,2,65*mib);
    check(reduced && reduced->slots==6 && (reduced->total+mib-1)/mib==3928);
    const PoolCost price{5940,412,155,135};
    check(!price.retry(20412,2,0));
    check(!price.retry(20412,2,20413));
    check(!price.retry(6352,2,1));
    check(!price.retry(6507,2,156));
    auto none=price.retry(6507,2,155);
    check(none && !none->slots);
    auto profiled=price;
    profiled.requires_bank=true;
    check(!profiled.retry(6507,2,155));
    auto kept=profiled.retry(6642,2,135);
    check(kept && kept->slots==1);
    auto last=price.retry(6642,2,135);
    check(last && last->slots==1);
    auto third=price.retry(7054,3,135);
    check(third && third->slots==1);
    for (int mean : {0,1,6,255,256}) {
        auto uniform=hot_offsets(mean,[](int,int){return 0;});
        for (int i=0;i<=40;++i) check(uniform[i]==i*mean);
    }
    auto skew=hot_offsets(6,[](int i,int j){return i==39 ? j : 0;});
    check(skew[39]==0 && skew[40]==240);
    for (int mean=240;mean<=256;++mean) {
        for (int start : {0,16,30}) {
            auto group=grouped_offsets(mean,[&](int i,int) {
                return i>=start && i<start+10 ? 0u : UINT32_MAX;
            });
            check(group[40]==40*mean && group[0]==0);
            for (int i=0;i<40;++i) {
                int count=group[i+1]-group[i];
                check(count==256-((i>=start && i<start+10) ? 4*(256-mean) : 0));
            }
        }
    }
    auto tied=grouped_offsets(248,[](int,int){return 0;});
    check(tied[10]==2240 && tied[11]==2496);
    constexpr Bytes size = 3 * 2048 * 512 / 256 * 144; // Q4_K
    constexpr Bytes bank = 40 * 256 * size;
    constexpr auto d = Memory::discrete;
    constexpr auto u = Memory::unified;
    auto p = evaluate({d, bank, 405 * 1024 * 1024}, size, 30).value();
    check(p.slots_per_gpu_layer == 24 && !p.needs_storage && p.host_bytes == bank);
    check(!evaluate({d, bank, 80 * size - 1}, size, 30));
    p = evaluate({d, 0, bank}, size, 0).value();
    check(!p.needs_storage && p.host_bytes == 0 && p.device_bytes == bank);
    p = evaluate({d, bank / 2, bank / 2}, size, 20).value();
    check(!p.needs_storage && p.host_bytes == bank / 2);
    p = evaluate({u, bank, bank}, size, 0).value();
    check(!p.needs_storage && p.host_bytes == bank && p.device_bytes == bank);
    p = evaluate({u, bank / 2, bank}, size, 0).value();
    check(p.needs_storage && p.device_bytes == bank / 2);
    p = evaluate({d, bank - 1, 0}, size, 40).value();
    check(p.needs_storage && p.host_bytes == bank - size && !p.device_bytes);
    check(!evaluate({d, bank, bank}, 0, 0));
    check(!evaluate({d, bank, bank}, size, 41));
    check(!evaluate({d, bank, bank}, std::numeric_limits<Bytes>::max(), 0));
}
