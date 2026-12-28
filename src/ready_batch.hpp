#pragma once
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <span>

namespace fd3 {
// At most one executor owns the shared scratch. While it runs, other
// callers queue their current frame. Never wait for a future arrival.
template<class Row, unsigned Limit>
class ReadyBatch {
    struct Ticket {
        Row row;
        bool done=false;
        std::exception_ptr failure{};
        std::condition_variable signal;
    };
    std::mutex mutex;
    std::deque<Ticket*> waiting;
    bool busy=false;

public:
    template<class Execute>
    void submit(Row row, unsigned width, Execute execute) {
        Ticket mine{row};
        std::unique_lock lock(mutex);
        waiting.push_back(&mine);
        mine.signal.wait(lock,[&]{return mine.done || (!busy && waiting.front()==&mine);});
        if (!mine.done) {
            busy=true;
            std::array<Ticket*,Limit> group;
            std::array<Row,Limit> rows;
            unsigned n=0;
            do {
                group[n]=waiting.front();
                rows[n]=group[n]->row;
                waiting.pop_front();
                ++n;
            } while (n<Limit && n<width && !waiting.empty());
            lock.unlock();
            std::exception_ptr error;
            try { execute(std::span<Row>(rows.data(),n)); }
            catch (...) { error=std::current_exception(); }
            lock.lock();
            for (unsigned i=0;i<n;++i) {
                group[i]->failure=error;
                group[i]->done=true;
                if (i) group[i]->signal.notify_one();
            }
            busy=false;
            if (!waiting.empty()) waiting.front()->signal.notify_one();
        }
        if (mine.failure) std::rethrow_exception(mine.failure);
    }
};
}
