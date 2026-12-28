#include "ready_batch.hpp"
#include <atomic>
#include <barrier>
#include <cstdlib>
#include <thread>
#include <vector>

static void check(bool ok) {
    if (!ok) std::abort();
}

int main() {
    fd3::ReadyBatch<int*,4> queue;
    std::atomic<int> running{0};
    std::barrier start(12);
    std::vector<std::thread> workers;
    for (int id=0;id<12;++id) workers.emplace_back([&,id] {
        start.arrive_and_wait();
        for (int i=0;i<100+id;++i) {
            int state=0;
            try {
                queue.submit(&state,3,[&](std::span<int*> rows) {
                    check(++running==1 && !rows.empty() && rows.size()<=3);
                    for (int* row:rows) {
                        check(!*row);
                        *row=i%7 ? 1 : -1;
                    }
                    std::this_thread::yield();
                    --running;
                    if (i%7==0) throw 7;
                });
                check(state==1);
            } catch (int code) {
                check(code==7 && state==-1);
            }
        }
    });
    for (auto& worker:workers) worker.join();
    int last=0;
    queue.submit(&last,3,[](auto rows) {
        check(rows.size()==1);
        *rows.front()=42;
    });
    check(last==42 && running==0);
}
