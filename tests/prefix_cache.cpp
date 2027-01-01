#include "prefix_cache.hpp"
#include <cstdlib>
#include <thread>
#include <atomic>
#include <barrier>

namespace {
void check(bool value) { if (!value) std::abort(); }
}

int main() {
    using namespace fd3;
    PrefixCache cache;
    const int header[]{5,7};
    const int other[]{5,8};
    Codes codes[2]{};
    PrefixKey a{{0,40,true,true},header,codes}, b=a, c=a;
    b.tokens=other;
    c.format.compact=false;
    auto fill=[](std::span<float> dst) { std::fill(dst.begin(),dst.end(),3.f); };
    auto read=[](std::span<const float> src) {
        check(src.size()==100 && std::all_of(src.begin(),src.end(),[](float v){ return v==3.f; }));
    };

    check(cache.save(a,100,fill));
    auto text=a;
    text.format.complete_text=true;
    check(!cache.restore(text,read));
    const auto one=cache.stats().bytes;
    check(one>400 && cache.restore(a,read));
    codes[1][9]=1;
    check(!cache.restore(a,read));
    codes[1][9]=0;
    check(!cache.restore(b,read) && !cache.restore(c,read));
    check(cache.restore(a,read));
    cache.reset(one*2);
    check(cache.save(a,100,fill) && cache.save(b,100,fill));
    check(cache.restore(a,read) && cache.save(c,100,fill));
    check(cache.restore(a,read) && !cache.restore(b,read) && cache.restore(c,read));
    check(cache.stats().evictions==1 && cache.stats().entries==2);
    check(!cache.save(b,1000,fill) && cache.stats().entries==2);

    // A reader pins its entire snapshot. An unplaceable write must not
    // discard another usable voice before discovering the shortfall.
    check(cache.restore(a,[&](auto) {
        check(!cache.save(b,101,fill));
        check(cache.stats().evictions==1 && cache.restore(c,read));
        check(cache.save(b,100,fill));
        check(!cache.restore(c,read) && cache.restore(b,read));
    }));
    check(cache.stats().bytes==2*one && cache.stats().evictions==2);

    cache.reset(one);
    check(cache.save(a,100,[&](std::span<float> dst) {
        std::thread peer([&] {
            check(!cache.restore(a,read));
            check(!cache.save(a,100,fill) && !cache.save(b,100,fill));
            check(cache.stats().bytes==one && cache.stats().entries==0);
        });
        peer.join();
        fill(dst);
    }));
    check(cache.restore(a,[&](std::span<const float> src) {
        std::thread peer([&] {
            check(cache.restore(a,read) && !cache.save(b,100,fill));
            try { cache.reset(0); std::abort(); } catch (const std::logic_error&) {}
        });
        peer.join();
        read(src);
    }));
    check(cache.stats().peak==one && cache.stats().hits==2);
    try {
        cache.restore(a,[](auto){ throw 1; });
        std::abort();
    } catch (int) {}
    try {
        cache.save(b,100,[](auto){ throw 2; });
        std::abort();
    } catch (int) {}
    check(cache.stats().bytes==0 && cache.stats().entries==0);
    check(cache.save(b,100,fill) && cache.restore(b,read));
    cache.reset(0);
    check(!cache.save(a,100,fill) && !cache.restore(b,read));

    std::atomic<int> computed=0;
    auto compute=[&]{ ++computed; };
    check(!cache.share(a,100,read,compute,fill) && computed==1);
    cache.reset(one*2);
    computed=0;
    std::barrier start(8);
    std::vector<std::thread> callers;
    for (int i=0;i<8;++i) callers.emplace_back([&] {
        start.arrive_and_wait();
        cache.share(a,100,read,compute,fill);
    });
    for (auto& caller:callers) caller.join();
    check(computed==1 && cache.stats().hits==7 && cache.stats().stores==1);

    cache.reset(one*2);
    std::thread follower;
    try {
        cache.share(a,100,read,[&] {
            check(cache.save(b,100,fill));
            follower=std::thread([&]{ cache.share(a,100,read,compute,fill); });
            throw 3;
        },fill);
        std::abort();
    } catch (int e) { check(e==3); }
    follower.join();
    check(computed==2 && cache.restore(a,read) && cache.restore(b,read));

    // The page preparation worker must finish before the entry is filled
    // or discarded, even when prompt evaluation throws.
    constexpr size_t words=(16u<<20)/sizeof(float);
    cache.reset(17u<<20);
    try {
        cache.share(a,words,read,[]{ throw 4; },fill);
        std::abort();
    } catch (int e) { check(e==4); }
    check(!cache.stats().bytes);
    check(!cache.share(a,words,read,compute,fill));
    check(cache.restore(a,[](std::span<const float> src) {
        check(src.size()==words && std::all_of(src.begin(),src.end(),[](float v){ return v==3.f; }));
    }));
}
