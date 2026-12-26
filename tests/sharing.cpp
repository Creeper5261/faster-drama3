#include "fd3.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Model=std::unique_ptr<fd3_model,decltype(&fd3_close)>;

void require(bool ok, const char* step) {
    if (!ok) {
        std::fprintf(stderr,"%s: %s\n",step,fd3_error());
        throw std::runtime_error(step);
    }
}

struct Buffer {
    fd3_model* handle;
    std::vector<int16_t> data;
    bool stop=false, rejected=false;
    static int sink(const int16_t* p, uint32_t n, void* context) noexcept {
        auto& out=*static_cast<Buffer*>(context);
        if (out.data.empty()) {
            Model nested(fd3_fork(out.handle),fd3_close);
            out.rejected=!nested && *fd3_error() &&
                fd3_cuda(out.handle,40,0,0,1)==FD3_ERROR;
        }
        if (!p || !n || n>out.data.capacity()-out.data.size()) return 0;
        out.data.insert(out.data.end(),p,p+n);
        return !out.stop;
    }
};

std::vector<int16_t> request(fd3_model* m, int id, bool cancel=false) {
    constexpr std::array text{"By the time I got home, the street was quiet.",
                              "How could they do that? Tell me why!"};
    fd3_options opt{};
    require(fd3_defaults(&opt,sizeof opt)==FD3_OK,"options");
    opt.max_frames=24;
    opt.seed=id ? 901 : 17;
    Buffer out{m,{},cancel};
    out.data.reserve(2048*opt.max_frames);
    int result=fd3_speak(m,text.at(id),&opt,&Buffer::sink,&out);
    require(cancel ? result==FD3_CANCELLED : result==FD3_LIMIT || result==FD3_OK,"speak");
    require(out.rejected && !out.data.empty(),"nested session operation or missing PCM");
    return out.data;
}
} // namespace

int main(int argc, char** argv) try {
    const char* path=argc>1 ? argv[1] : std::getenv("FD3_TEST_MODEL");
    if (!path || !*path) return 77;
    Model a(fd3_open(path),fd3_close);
    require(bool(a),"open");
    auto flags=FD3_CACHE_PREFIX|FD3_BATCH_PREFILL|FD3_ASYNC_DAC|FD3_PIPELINE|
               FD3_SHORT_PACKETS|FD3_PACED_PACKETS|FD3_ADAPTIVE_SLOTS;
    require(fd3_cuda_ex(a.get(),40,2,0,1,flags)==FD3_OK,"configure");
    require(!fd3_fork(a.get()),"fork before warmup");
    request(a.get(),0);
    Model b(fd3_fork(a.get()),fd3_close);
    require(bool(b),"fork");
    const auto x=request(a.get(),0), y=request(a.get(),1);
    require(x!=y,"reference collision");
    fd3_options oversized{};
    fd3_defaults(&oversized,sizeof oversized);
    Buffer unused{b.get()};
    require(fd3_speak(b.get(),"Test",&oversized,&Buffer::sink,&unused)==FD3_ERROR,"capacity");
    auto other=std::async(std::launch::async,request,b.get(),1,false);
    const auto start=request(a.get(),0,true);
    require(start.size()<x.size() && std::equal(start.begin(),start.end(),x.begin()),"cancel");
    require(other.get()==y,"peer contamination");
    auto retry=std::async(std::launch::async,request,a.get(),1,false);
    require(request(b.get(),0)==x && retry.get()==y,"swapped replay");
    a.reset();
    require(request(b.get(),1)==y,"peer after parent close");
    Model c(fd3_fork(b.get()),fd3_close);
    require(bool(c),"fork from sibling");
    b.reset();
    require(request(c.get(),0)==x,"second generation of handles");
    require(fd3_cuda_ex(c.get(),40,7,4096,1,flags)==FD3_OK,"set bounded plan");
    request(c.get(),0);
    Model rejected(fd3_fork(c.get()),fd3_close);
    require(!rejected && *fd3_error(),"session beyond budget");
    request(c.get(),1);
    require(fd3_cuda_ex(c.get(),40,0,0,1,flags&~FD3_ADAPTIVE_SLOTS)==FD3_OK,"no slots");
    auto cold=request(c.get(),0);
    Model d(fd3_fork(c.get()),fd3_close);
    require(d && request(d.get(),0)==cold,"shared model without hot experts");
    std::puts("Independent PCM replay passed");
    return 0;
} catch (const std::exception&) { return 1; }
