#include "sampling.hpp"
#include <sstream>
#include <stdexcept>

namespace {
void check_retry_choice(fd3::Mode mode, uint32_t seed, int base, int first, int retry) {
    // Three tied columns. With these seeds the second draw (or argmax)
    // differs from the first. Standard sampling exempts a repeated EOS.
    fd3::Vec logits(4097, -80.f);
    logits[base] = logits[base+1] = logits[base+2] = 0.f;
    for (bool trace : {false, true}) {
        fd3::Sampler fresh(seed, {mode}), repeated(seed, {mode});
        fresh.trace(trace);
        repeated.trace(trace);
        repeated.observe(first);
        if (fresh.semantic(logits) != first || repeated.semantic(logits) != retry)
            throw std::runtime_error("semantic retry choice");
    }
}

void check_retry_stream(fd3::Mode mode) {
    fd3::Sampler plain(901, {mode}), traced(901, {mode});
    traced.trace(true);
    fd3::Vec semantic(4097), residual(4096);
    for (int i=0;i<4096;++i) residual[i]=-.01f*(i%97);
    for (int step=0;step<24;++step) {
        // Alternate fresh winners, forced repeats and EOS. Tracing always
        // materializes the second draw even when its result is unused.
        int peak=step%6<2 ? 0 : 1+step/2;
        semantic.assign(semantic.size(),-80.f);
        semantic[peak]=20.f;
        if (plain.semantic(semantic)!=traced.semantic(semantic))
            throw std::runtime_error("semantic retry drift");
        for (int book=1;book<10;++book)
            if (plain.residual(residual)!=traced.residual(residual))
                throw std::runtime_error("residual stream shifted after retry");
    }
}
}

int main() {
    check_retry_choice(fd3::Mode::standard, 17, 1, 1, 2);
    check_retry_choice(fd3::Mode::ras, 17, 1, 1, 2);
    check_retry_choice(fd3::Mode::standard, 17, 0, 0, 0);
    check_retry_choice(fd3::Mode::ras, 17, 0, 0, 1);
    check_retry_choice(fd3::Mode::argmax, 901, 1, 2, 1);
    for (auto mode : {fd3::Mode::standard,fd3::Mode::argmax,fd3::Mode::ras})
        check_retry_stream(mode);
    fd3::Vec x(4096);
    for (int i = 0; i < 4096; ++i) x[i] = -.02f*i;
    fd3::Sampler standard(17, {});
    // CPU torch exponential draws over the sorted full vocabulary, including masked ranks.
    for (int expected : {8,2,10,8,19,6,18,16,15,5})
        if (standard.residual(x) != expected) throw std::runtime_error("sampler stream");
    x[3000] = 100;
    if (standard.residual(x) != 3000) throw std::runtime_error("default vocabulary");
    for (auto mode : {fd3::Mode::ras, fd3::Mode::argmax}) {
        fd3::Sampler ref(17, {mode, .7f, 0, .7f, .001f});
        if (ref.residual(x) != 0) throw std::runtime_error("best legal residual");
    }
    for (int i=1024; i<4096; ++i) x[i]=100;
    fd3::Sampler masked(17, {fd3::Mode::ras,.7f,30});
    if (masked.residual(x)!=0) throw std::runtime_error("all top-k columns illegal");
    for (int i=1024; i<4096; ++i) x[i]=-.02f*i;
    fd3::Sampler repeat(17, {fd3::Mode::argmax});
    repeat.trace(true);
    repeat.observe(8);
    x[3000] = -60;
    if (repeat.semantic(x) != 0) throw std::runtime_error("repeat fallback");
    std::ostringstream trace;
    repeat.flush(trace, 7);
    if (trace.str().find("draw 7 1 ") == std::string::npos || !trace.str().ends_with(" 1 0\n"))
        throw std::runtime_error("missing argmax retry");
    fd3::Sampler plain(17, {fd3::Mode::argmax});
    plain.observe(8);
    plain.semantic(x);
    if (repeat.residual(x) != plain.residual(x)) throw std::runtime_error("trace RNG drift");
    try {
        fd3::Sampler invalid(17, {fd3::Mode::standard, .7f, 30, .7f, .1f});
        return 1;
    } catch (const std::invalid_argument&) {}
}
