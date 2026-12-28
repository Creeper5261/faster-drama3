#include "hot_layout.hpp"
#include "placement.hpp"
#include <cstdlib>
#include <limits>

static void check(bool ok) {
    if (!ok) std::abort();
}

int main() {
    using namespace fd3;
    check(!fit_pool(100,0,10,3,5,1));
    check(!fit_pool(100,2,90,11,5,1));
    check(!fit_pool(100,2,101,0,5,1));
    check(!fit_pool(100,2,10,20,12,0));
    check(!fit_pool(100,3,10,std::numeric_limits<Bytes>::max(),3,1));
    auto zero=fit_pool(100,2,90,10,5,1);
    check(zero && zero->slots==0 && zero->total==100);
    auto one=fit_pool(105,2,90,10,5,3);
    check(one && one->slots==1 && one->total==105);
    auto three=fit_pool(112,2,90,10,5,3);
    check(three && three->slots==3 && three->total==111);
    auto full=fit_pool(std::numeric_limits<Bytes>::max(),1,90,10,5,3);
    check(full && full->slots==256 && full->total==860);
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
