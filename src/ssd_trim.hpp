#pragma once
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace fd3 {
// Advisory, single-producer queue for the 40 x 256 mapped expert bank.
// Backpressure drops hints, never a model request. A callback must not throw.
class ExpertTrimQueue {
    struct Work { int key; uint64_t version; };
    std::function<bool(int)> trim;
    std::array<Work,512> jobs{};
    std::array<uint64_t,40*256> versions{};
    size_t head=0, count=0;
    int active=-1;
    bool done=false;
    std::mutex mutex;
    std::condition_variable wake, idle;
public:
    // The sole producer reads these counters only after flush().
    size_t peak=0;
    uint64_t dropped=0, stale=0, errors=0;
private:
    std::thread worker;

public:
    explicit ExpertTrimQueue(std::function<bool(int)> fn):trim(std::move(fn)),worker([this]{ run(); }) {}
    ~ExpertTrimQueue() {
        {
            std::lock_guard lock(mutex);
            done=true;
        }
        wake.notify_one();
        worker.join();
    }
private:
    void run() {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock,[&]{return done || count;});
            if (!count) return;
            auto [key,version]=jobs[head];
            head=(head+1)%jobs.size();
            --count;
            if (version!=versions[key]) ++stale;
            else {
                active=key;
                lock.unlock();
                bool ok=trim(key);
                lock.lock();
                if (!ok) ++errors;
                active=-1;
            }
            idle.notify_all();
        }
    }
public:
    // Cancel queued trims of the incoming tile. If one already started,
    // the caller must not start reading that row until the trim finishes.
    void submit(const int* keys,int n,const int* expired,int m) {
        std::unique_lock lock(mutex);
        for (int i=0;i<n;++i) {
            int k=keys[i];
            ++versions[k];
            if (active==k) idle.wait(lock,[&]{return active!=k;});
        }
        for (int i=0;i<m;++i) {
            int k=expired[i];
            if (count==jobs.size()) { ++dropped; continue; }
            jobs[(head+count)%jobs.size()]={k,versions[k]};
            ++count;
        }
        peak=std::max(peak,count);
        lock.unlock();
        if (m) wake.notify_one();
    }
    void flush() {
        std::unique_lock lock(mutex);
        idle.wait(lock,[&]{return !count && active<0;});
    }
};
}
