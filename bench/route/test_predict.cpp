#include "predict.hpp"
#include <iostream>

using namespace fd3::routing;

static void check(bool ok) {
    if(!ok) throw std::runtime_error("predictor invariant");
}
static Ids row(unsigned t,int l) {
    Ids ids{};
    for(int i=0;i<8;++i) ids[i]=uint8_t((t%3)*16+i+l);
    return ids;
}

int main() try {
    Pool hot{};
    for(auto& layer:hot) std::fill_n(layer.begin(),6,1);
    Predictor trained(hot,2);
    for(int t=0;t<80;++t) for(int l=0;l<40;++l)
        trained.observe(l,row(t,l),{});
    trained.freeze();
    // Isolated policies must produce exactly the candidates scored by the chooser.
    for(int m=0;m<mix;++m) {
        auto p=trained, q=trained;
        unsigned tags=0, transitions=0, changed=0;
        for(int t=0;t<24;++t) for(int l=0;l<40;++l) {
            auto d=p.predict(l), e=q.predict(l,Method(m));
            check(d.pick[m].ids==e.pick[m].ids);
            check(d.chosen>=0 && d.chosen<mix && d.pick[mix].ids==d.pick[d.chosen].ids);
            for(auto& k:d.pick) {
                check(k.count==2 && k.ids[0]!=k.ids[1]);
                for(int j=0;j<2;++j) check(!hot[l][k.ids[j]]);
            }
            tags+=d.provider[d.pick[tage].ids[0]]!=0;
            transitions+=d.support;
            changed+=d.chosen!=fixed;
            if(t==0 && l==0) check(!d.support && d.chosen==fixed);
            auto ids=row(t,l);
            p.observe(l,ids,d);
            q.observe(l,ids,e,Method(m));
        }
        check(tags && transitions && changed);
        p.freeze();
        auto d=p.predict(0);
        check(!d.support && d.chosen==fixed && d.pick[recent].ids==d.pick[fixed].ids);
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
