#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fd3::routing {

using Ids = std::array<uint8_t,8>;
using Mask = std::array<uint8_t,256>;
using Pool = std::array<Mask,40>;
enum Method { fixed, frequency, recent, tage, markov, mix, methods };
constexpr const char* names[]={"fixed","frequency","recent","tage","markov","mix"};
using Scores = std::array<float,256>;
struct Pick {
    std::array<uint8_t,4> ids{};
    unsigned count=0;
    int hits(const Mask& actual) const {
        int result=0;
        for(unsigned i=0;i<count;++i) result+=actual[ids[i]];
        return result;
    }
};

// A binary stream per (layer, expert). Use tags to detect collisions and
// variable histories to distinguish persistence, gaps and reappearance.
// The final ranker competes only for nonresident work. A true negative on
// any of the other 248 experts is never credited as a prefetch hit.
class History {
    struct Entry {
        uint16_t tag=0;
        int8_t value=0;
        uint8_t useful=0;
    };
    static constexpr int depth=5, size=32768;
    std::vector<Entry> table=std::vector<Entry>(depth*size);
    uint16_t past[40][256]{};
    struct Match {
        Entry* provider;
        int bank;
        int fallback;
        int value;
    };
    static uint32_t key(int pc,unsigned hist,int bank) {
        unsigned pattern=hist & ((1u<<(1<<bank))-1);
        return ((pc<<16)|pattern)*0x9e3779b1u;
    }
    Entry& at(uint32_t k,int bank) { return table[bank*size+((k^(k>>16))&(size-1))]; }
    static uint16_t tag(uint32_t k) { return uint16_t(k>>16); }
    Match lookup(int pc,unsigned hist) {
        Match m{nullptr,-1,0,0};
        for(int b=depth-1;b>=0;--b) {
            auto k=key(pc,hist,b);
            auto& e=at(k,b);
            if(e.value==0 || e.tag!=tag(k)) continue;
            if(m.provider) { m.fallback=e.value; break; }
            m={&e,b,0,e.value};
        }
        return m;
    }
public:
    void reset() { for(auto& h:past) std::fill_n(h,256,0); }
    void predict(int layer,const Mask& resident,Scores& score,Mask& provider) {
        for(int id=0;id<256;++id) {
            provider[id]=0;
            if(resident[id] || !past[layer][id]) continue;
            auto m=lookup(256*layer+id,past[layer][id]);
            provider[id]=uint8_t(m.bank+1);
            // Weak negative providers still let the frequency prior compete.
            score[id]+=0.085f*float(m.value);
        }
    }
    void update(int layer,const Mask& actual) {
        for(int id=0;id<256;++id) {
            auto& h=past[layer][id];
            bool hit=actual[id];
            if(h) {
                int pc=256*layer+id;
                auto m=lookup(pc,h);
                if(m.provider) {
                    auto& e=*m.provider;
                    if((m.value>0)!=(m.fallback>0))
                        e.useful=uint8_t(std::clamp(int(e.useful)+((m.value>0)==hit ? 1:-1),0,3));
                    e.value=int8_t(std::clamp(m.value+(hit ? 1:-1),-3,4));
                }
                if((m.value>0)!=hit) {
                    for(int b=m.bank+1;b<depth;++b) {
                        uint32_t k=key(pc,h,b);
                        auto& e=at(k,b);
                        if(e.useful && e.value) { --e.useful; continue; }
                        e={tag(k),int8_t(hit ? 1:-1),0};
                        break;
                    }
                }
            }
            h=uint16_t((h<<1)|hit);
        }
    }
};

// Conditional frequencies given the previous frame's experts or those
// already revealed in the preceding layer. No current-row input is read.
class Markov {
    struct Row {
        std::array<uint16_t,256> next{};
        unsigned observations=0;
    };
    std::vector<Row> rows=std::vector<Row>(80*256);
public:
    unsigned add(int context,const Ids& ids,Scores& scores) const {
        unsigned supports=0;
        for(int id:ids) {
            const auto& r=rows[context*256+id];
            if(!r.observations) continue;
            ++supports;
            float s=1.f/(r.observations+8);
            for(int j=0;j<256;++j) scores[j]+=s*r.next[j];
        }
        return supports;
    }
    void update(int context,const Ids& ids,const Ids& truth) {
        for(int id:ids) {
            auto& r=rows[context*256+id];
            if(r.observations>=65535) {
                r.observations/=2;
                for(auto& n:r.next) n/=2;
            }
            ++r.observations;
            for(int j:truth) ++r.next[j];
        }
    }
};

struct Decision {
    Pick pick[methods]{};
    Mask provider{};
    unsigned support=0;
    int chosen=0;
};
class Predictor {
    struct Layer {
        Ids last{};
        bool known=false;
        std::array<unsigned,256> count{};
        std::array<float,mix> merit{};
        Pick prior;
        unsigned visits=0;
    };
    Layer layers[40]{};
    Pool resident;
    unsigned budget;
    History tags;
    Markov transitions;
    static Pick top(const Scores& score,const Mask& mask,unsigned k) {
        Pick p;
        for(int i=0;i<256;++i) {
            if(mask[i] || (p.count==k && score[i]<=score[p.ids[k-1]])) continue;
            unsigned j=std::min(p.count,k-1);
            while(j && score[i]>score[p.ids[j-1]]) {
                p.ids[j]=p.ids[j-1];
                --j;
            }
            p.ids[j]=uint8_t(i);
            if(p.count<k) ++p.count;
        }
        return p;
    }
    static Scores frequencies(const Layer& b) {
        Scores values;
        float norm=1.f/std::max(1u,b.visits);
        for(int i=0;i<256;++i) values[i]=norm*b.count[i];
        return values;
    }
public:
    Predictor(const Pool& hot,unsigned k) : resident(hot),budget(k) {
        resize(k);
    }
    void resize(unsigned k) {
        if(!k || k>4) throw std::invalid_argument("predictor budget");
        for(const auto& layer:resident)
            if(std::count(layer.begin(),layer.end(),0)<int(k))
                throw std::invalid_argument("too few nonresident experts");
        budget=k;
        freeze();
    }
    void reset_history() {
        tags.reset();
        for(auto& l:layers) l.known=false;
    }
    void freeze() {
        reset_history();
        for(int l=0;l<40;++l) {
            layers[l].prior=top(frequencies(layers[l]),resident[l],budget);
            layers[l].merit.fill(0);
        }
    }
    // Separate prediction and observation form a hard causal boundary.
    Decision predict(int l,Method mode=mix) {
        const Layer& b=layers[l];
        Decision d;
        d.pick[fixed]=b.prior;
        if(mode==fixed) return d;
        Scores freq=frequencies(b);
        if(mode==mix || mode==frequency) d.pick[frequency]=top(freq,resident[l],budget);
        if(mode==mix || mode==recent) {
            auto s=freq;
            if(b.known) for(int j=0;j<8;++j) s[b.last[j]]+=float(10-j);
            d.pick[recent]=top(s,resident[l],budget);
        }
        if(mode==mix || mode==tage) {
            auto s=freq;
            tags.predict(l,resident[l],s,d.provider);
            d.pick[tage]=top(s,resident[l],budget);
        }
        if(mode==mix || mode==markov) {
            auto s=freq;
            if(b.known) d.support+=transitions.add(l,b.last,s);
            if(l) d.support+=transitions.add(40+l,layers[l-1].last,s);
            d.pick[markov]=top(s,resident[l],budget);
        }
        if(mode==mix) {
            d.chosen=int(std::max_element(b.merit.begin(),b.merit.end())-b.merit.begin());
            d.pick[mix]=d.pick[d.chosen];
        }
        return d;
    }
    void observe(int l,const Ids& ids,const Decision& d,Method mode=mix) {
        if(mode==fixed) return;
        auto& b=layers[l];
        Mask actual{};
        for(int id:ids) { actual[id]=1; ++b.count[id]; }
        ++b.visits;
        if(mode==mix || mode==tage) tags.update(l,actual);
        if(mode==mix || mode==markov) {
            if(b.known) transitions.update(l,b.last,ids);
            if(l) transitions.update(40+l,layers[l-1].last,ids);
        }
        if(mode==mix) {
            for(int m=0;m<mix;++m)
                b.merit[m]=.9375f*b.merit[m]+d.pick[m].hits(actual);
        }
        b.last=ids;
        b.known=true;
    }
};
} // namespace fd3::routing
