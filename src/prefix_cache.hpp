#pragma once

#include "model.hpp"
#include <algorithm>
#include <list>
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>

namespace fd3 {

// The owning model fixes the weights, codec, tokenizer and layout version.
// No key or activation survives the model or crosses a process boundary.
struct PrefixFormat {
    int device, cpu_layers;
    bool compact, batched;
    bool complete_text=false;
    bool instruction=false;
    bool operator==(const PrefixFormat&) const = default;
};
struct PrefixKey {
    PrefixFormat format;
    std::span<const int> tokens;
    std::span<const Codes> audio;
};

class PrefixCache {
public:
    struct Stats {
        size_t budget=512u<<20, bytes=0, peak=0, entries=0;
        uint64_t hits=0, misses=0, stores=0, evictions=0, skipped=0;
    };

    Stats stats() const {
        std::lock_guard guard(mutex_);
        return stats_;
    }

    // Only idle storage can be reconfigured. A zero budget disables reuse.
    void reset(size_t budget) {
        std::lock_guard guard(mutex_);
        for (const auto& entry : lru_)
            if (entry.busy()) throw std::logic_error("prefix transfer in progress");
        lru_.clear();
        stats_=Stats{budget};
    }

    // Reserve a cache entry before computing the envelope. A racing
    // miss waits only for the matching producer. If its write fails or
    // storage is unavailable, the caller can still compute privately.
    template<class Load, class Compute, class Save>
    bool share(const PrefixKey& key, size_t count, Load&& load, Compute&& compute, Save&& store) {
        if (restore(key,load,true)) return true;
        if (save(key,count,[&](auto dst) {
            // A new snapshot owns ordinary, initially uncommitted host pages.
            // Fault them in while prefill runs, before the DMA destination is
            // needed. The entry stays private until both writes have finished.
            std::future<void> prepare;
            if (dst.size_bytes() >= (16u << 20)) {
                prepare=std::async([dst] {
                    for (size_t i=0;i<dst.size();i+=4096/sizeof(float)) dst[i]=0;
                });
            }
            compute();
            if (prepare.valid()) prepare.get();
            store(dst);
        })) return false;
        if (restore(key,load,true,false)) return true;
        compute();
        return false;
    }

    // The callback completes both stream transfers before returning. Never
    // hold the LRU mutex during a device copy or while waiting on a stream.
    template<class Load>
    bool restore(const PrefixKey& key, Load&& load, bool wait=false, bool record_miss=true) {
        std::unique_lock lock(mutex_);
        auto it=find(key);
        while (wait && it!=lru_.end() && !it->ready) {
            published_.wait(lock);
            it=find(key);
        }
        if (it==lru_.end() || !it->ready) {
            if (record_miss) ++stats_.misses;
            return false;
        }
        ++it->readers;
        lru_.splice(lru_.begin(), lru_, it);
        lock.unlock();
        try {
            load(std::span<const float>(it->values.get(),it->count));
        } catch (...) {
            lock.lock();
            --it->readers;
            throw;
        }
        lock.lock();
        --it->readers;
        ++stats_.hits;
        return true;
    }

    template<class Save>
    bool save(const PrefixKey& key, size_t count, Save&& save_state) {
        std::unique_lock lock(mutex_);
        const auto header=sizeof(Entry)+2*sizeof(void*)+key.tokens.size_bytes()+key.audio.size_bytes();
        if (!count || header>stats_.budget || count>(stats_.budget-header)/sizeof(float) ||
            find(key)!=lru_.end()) {
            ++stats_.skipped;
            return false;
        }
        const auto bytes=header+count*sizeof(float);
        // Locate a sufficient LRU suffix before evicting anything. A
        // concurrent transfer can leave too little reclaimable space.
        auto victim=lru_.end();
        auto remaining=stats_.bytes;
        while (remaining>stats_.budget-bytes) {
            if (victim==lru_.begin()) {
                ++stats_.skipped;
                return false;
            }
            --victim;
            if (!victim->busy()) remaining-=victim->bytes;
        }
        while (victim!=lru_.end()) {
            if (victim->busy()) {
                ++victim;
                continue;
            }
            victim=lru_.erase(victim);
            --stats_.entries;
            ++stats_.evictions;
        }
        stats_.bytes=remaining;
        // Reserve the entire snapshot, including in-flight writes. Ordinary
        // host memory keeps the locked page count independent of voice count.
        try {
            lru_.emplace_front(key,count,bytes);
        } catch (const std::bad_alloc&) {
            ++stats_.skipped;
            return false;
        }
        auto it=lru_.begin();
        stats_.bytes+=bytes;
        stats_.peak=std::max(stats_.peak,stats_.bytes);
        lock.unlock();
        try {
            save_state(std::span<float>(it->values.get(),count));
        } catch (...) {
            lock.lock();
            lru_.erase(it);
            stats_.bytes-=bytes;
            published_.notify_all();
            throw;
        }
        lock.lock();
        it->ready=true;
        published_.notify_all();
        ++stats_.entries;
        ++stats_.stores;
        return true;
    }

private:
    struct Entry {
        PrefixFormat format;
        std::vector<int> tokens;
        std::vector<Codes> audio;
        std::unique_ptr<float[]> values;
        size_t count,bytes,readers=0;
        bool ready=false;

        Entry(const PrefixKey& k, size_t n, size_t charge)
            : format(k.format), tokens(k.tokens.begin(),k.tokens.end()),
              audio(k.audio.begin(),k.audio.end()), values(new float[n]),
              count(n), bytes(charge) {}
        bool busy() const { return !ready || readers!=0; }
        bool matches(const PrefixKey& k) const {
            return format==k.format &&
                std::equal(tokens.begin(),tokens.end(),k.tokens.begin(),k.tokens.end()) &&
                std::equal(audio.begin(),audio.end(),k.audio.begin(),k.audio.end());
        }
    };
    std::list<Entry>::iterator find(const PrefixKey& k) {
        return std::find_if(lru_.begin(),lru_.end(),[&](const Entry& e){ return e.matches(k); });
    }
    mutable std::mutex mutex_;
    std::list<Entry> lru_;
    Stats stats_;
    std::condition_variable published_;
};

} // namespace fd3
