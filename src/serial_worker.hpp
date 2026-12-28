#pragma once
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <thread>
#include <utility>

namespace fd3 {
// Single producer, single outstanding job. The caller consumes the future
// before submitting another job. Destruction joins even on cancellation.
class SerialWorker {
    std::mutex mutex;
    std::condition_variable ready;
    bool stop=false;
    std::packaged_task<void()> next;
    std::thread thread;

    void run() {
        for (;;) {
            std::unique_lock guard(mutex);
            ready.wait(guard,[&]{return stop || next.valid();});
            if (!next.valid()) return;
            auto task=std::move(next);
            guard.unlock();
            task();
        }
    }
public:
    SerialWorker() : thread([this]{run();}) {}
    ~SerialWorker() {
        {
            std::lock_guard guard(mutex);
            stop=true;
        }
        ready.notify_one();
        thread.join();
    }
    template<class Fn> auto submit(Fn fn) {
        std::packaged_task<std::invoke_result_t<Fn>()> work(std::move(fn));
        auto result=work.get_future();
        {
            std::lock_guard guard(mutex);
            if (next.valid()) throw std::logic_error("worker already queued");
            next=std::packaged_task<void()>(std::move(work));
        }
        ready.notify_one();
        return result;
    }
};
}
