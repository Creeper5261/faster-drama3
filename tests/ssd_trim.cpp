#include "ssd_trim.hpp"
#include <atomic>
#include <chrono>
#include <future>
#include <numeric>
#include <stdexcept>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("expert trim queue invariant");
}

int main() {
    using namespace std::chrono_literals;
    std::promise<void> started, release;
    std::atomic<int> calls=0;
    {
        fd3::ExpertTrimQueue q([&](int key) {
            ++calls;
            if (key==0) {
                started.set_value();
                release.get_future().wait();
            }
            return key!=3;
        });
        int first=0;
        q.submit(nullptr,0,&first,1);
        started.get_future().wait();
        std::array<int,513> batch{};
        std::iota(batch.begin(),batch.end(),1);
        q.submit(nullptr,0,batch.data(),int(batch.size()));
        q.submit(batch.data(),2,nullptr,0);
        // The producer cannot return while the callback owns row zero.
        auto incoming=std::async(std::launch::async,[&]{ q.submit(&first,1,nullptr,0); });
        auto blocked=incoming.wait_for(20ms);
        release.set_value();
        incoming.get();
        q.flush();
        check(blocked==std::future_status::timeout);
        check(q.peak==512 && q.dropped==1 && q.stale==2 && q.errors==1);
        check(calls==511);
        q.submit(nullptr,0,batch.data(),2);
    }
    check(calls==513);
}
