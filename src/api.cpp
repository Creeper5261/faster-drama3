#include "fd3.h"
#include "new_output.hpp"
#include "prefix_cache.hpp"
#include "dac.hpp"
#include "reference_wav.hpp"
#ifdef FD3_CUDA
#include "hybrid.hpp"
#endif
#include "session.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <omp.h>
#include <stdexcept>

struct fd3_model {
    struct Resources {
        fd3::Model weights;
        fd3::Tokenizer tokenizer;
        std::shared_ptr<fd3::PrefixCache> prefixes=std::make_shared<fd3::PrefixCache>();
        Resources(const char* path, bool preload)
            : weights(std::filesystem::path(reinterpret_cast<const char8_t*>(path)),preload),
              tokenizer(weights) {}
    };
    std::shared_ptr<const Resources> resources;
    std::vector<fd3::Reference> references;
    mutable std::atomic_flag busy{};
#ifdef FD3_CUDA
    std::unique_ptr<fd3::Hybrid> hybrid;
#endif
    fd3_model(const char* path,bool preload) : resources(std::make_shared<Resources>(path,preload)) {}
    explicit fd3_model(fd3_model& src, fd3_cuda_pressure* pressure) : resources(src.resources), references(src.references) {
#ifdef FD3_CUDA
        if (src.hybrid) {
            hybrid=std::make_unique<fd3::Hybrid>(*src.hybrid,fd3::ShareWeights{},pressure);
            return;
        }
#endif
        if (pressure) throw std::invalid_argument("pool fork requires a CUDA session");
    }
};

namespace {
struct Operation {
    const fd3_model& model;
    explicit Operation(const fd3_model& m) : model(m) {
        if (model.busy.test_and_set()) throw std::logic_error("session already in use");
    }
    ~Operation() { model.busy.clear(); }
};

thread_local char error_text[1024]{};

int failed(const char* message) noexcept {
    std::snprintf(error_text, sizeof error_text, "%s", message);
    return FD3_ERROR;
}

// Do not permanently change the embedding application's OpenMP settings.
struct Threads {
    int previous = omp_get_max_threads();
    Threads() {
        if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::min(8, previous));
    }
    ~Threads() { omp_set_num_threads(previous); }
};

template<class Input>
uint32_t encode_wav(const fd3_model* model, const Input& input, int32_t* codes, uint32_t capacity) try {
    if (!model || !codes || !capacity) throw std::invalid_argument("invalid WAV request");
    Operation use(*model);
    Threads threads;
    auto samples=fd3::read_reference_wav(input,std::min<uint32_t>(capacity,FD3_MAX_REFERENCE_FRAMES));
    auto& res=*model->resources;
    std::vector<fd3::Codes> frames;
#ifdef FD3_CUDA
    if (model->hybrid)
        frames=model->hybrid->encode_reference(res.weights,samples);
    else
#endif
        frames=fd3::Dac::encode(res.weights,samples);
    if (frames.empty() || frames.size()>capacity) throw std::runtime_error("invalid WAV frame count");
    for (const auto& row : frames) codes=std::copy(row.begin(),row.end(),codes);
    error_text[0]=0;
    return uint32_t(frames.size());
} catch(const std::exception& e) { failed(e.what()); return 0; }
  catch(...) { failed("reference encoding failed"); return 0; }
}

extern "C" {
uint32_t fd3_version() { return FD3_ABI_VERSION; }
const char* fd3_error() { return error_text; }
void fd3_close(fd3_model* model) { delete model; }

const char* fd3_expert_format(const fd3_model* model) try {
    if (!model) throw std::invalid_argument("null model");
    const auto [q4, q8] = model->resources->weights.expert_counts();
    return q4 == 120 ? "Q4_K" : q8 == 120 ? "Q8_0" : "other";
} catch (const std::exception& e) {
    failed(e.what());
    return nullptr;
} catch (...) {
    failed("failed to inspect expert format");
    return nullptr;
}

int fd3_defaults(fd3_options* options, uint32_t size) {
    if (!options || size != sizeof(fd3_options)) return failed("incompatible fd3_options");
    *options = {size, 17, 2048, FD3_STANDARD, .7f, 30, .7f, -1.f, nullptr};
    error_text[0] = 0;
    return FD3_OK;
}

static fd3_model* open_model(const char* path,bool preload) try {
    error_text[0] = 0;
    if (!path || !*path) throw std::invalid_argument("expected model path");
    return new fd3_model(path,preload);
} catch (const std::exception& e) {
    failed(e.what());
    return nullptr;
} catch (...) {
    failed("model initialization failed");
    return nullptr;
}

fd3_model* fd3_open(const char* path) { return open_model(path,false); }
fd3_model* fd3_open_preloaded(const char* path) { return open_model(path,true); }

static fd3_model* fork_model(fd3_model* source, fd3_cuda_pressure* pressure) try {
    error_text[0]=0;
    if (!source) throw std::invalid_argument("missing source session");
    Operation use(*source);
    return new fd3_model(*source,pressure);
} catch(const std::exception& e) { failed(e.what()); return nullptr; }
  catch(...) { failed("session initialization failed"); return nullptr; }

fd3_model* fd3_fork(fd3_model* source) { return fork_model(source,nullptr); }

fd3_model* fd3_fork_pool(fd3_model* source, fd3_cuda_pressure* pressure) {
    if (!pressure || pressure->size!=sizeof(*pressure)) {
        failed("incompatible fd3_cuda_pressure");
        return nullptr;
    }
    *pressure={sizeof(*pressure),0,0,0};
    return fork_model(source,pressure);
}

int fd3_reusable(const fd3_model* model) try {
    if (!model) return 0;
    Operation use(*model);
#ifdef FD3_CUDA
    if (model->hybrid && model->hybrid->invalid) return 0;
#endif
    return 1;
} catch (...) { return 0; }

int fd3_cuda(fd3_model* model,uint32_t cpu,uint32_t slots,uint32_t mib,uint32_t compact) {
    return fd3_cuda_ex(model,cpu,slots,mib,compact,0);
}

int fd3_cuda_ex(fd3_model* model,uint32_t cpu,uint32_t slots,uint32_t mib,uint32_t compact,
                uint32_t flags) try {
#ifdef FD3_CUDA
    if (!model || cpu>40 || slots>256 || compact>1 || flags>255) return failed("invalid CUDA plan");
    Operation use(*model);
    model->hybrid=std::make_unique<fd3::Hybrid>(cpu,slots,mib,compact!=0,flags);
    model->hybrid->prefixes=model->resources->prefixes;
    error_text[0]=0;
    return FD3_OK;
#else
    return failed("built without FD3_CUDA");
#endif
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("CUDA configuration failed"); }

int fd3_warmup_icl(fd3_model* model, uint32_t flags) try {
    if (!model || (flags & ~FD3_ICL_PREFAULT)) return failed("invalid ICL warmup options");
    Operation use(*model);
#ifdef FD3_CUDA
    if (model->hybrid) {
        auto& r=*model->resources;
        model->hybrid->warmup_icl(r.weights,r.tokenizer.reference_header(),flags & FD3_ICL_PREFAULT);
        error_text[0]=0;
        return FD3_OK;
    }
#endif
    return failed("ICL warmup requires CUDA");
} catch (const std::exception& e) { return failed(e.what()); }
  catch (...) { return failed("ICL warmup failed"); }

int fd3_prefix_cache_reset(fd3_model* model, uint32_t mib) try {
    if (!model || mib>(SIZE_MAX>>20)) return failed("invalid prefix cache budget");
    Operation use(*model);
    model->resources->prefixes->reset(size_t(mib)<<20);
    error_text[0]=0;
    return FD3_OK;
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("prefix cache reset failed"); }

int fd3_prefix_cache_stats(const fd3_model* model, fd3_cache_stats* out) try {
    if (!model || !out || out->size!=sizeof(*out)) return failed("invalid prefix cache query");
    Operation use(*model);
    const auto s=model->resources->prefixes->stats();
    *out={sizeof(*out),uint32_t(s.entries),s.budget,s.bytes,s.peak,
          s.hits,s.misses,s.stores,s.evictions,s.skipped};
    error_text[0]=0;
    return FD3_OK;
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("prefix cache query failed"); }

uint32_t fd3_encode_wav(const fd3_model* model, const char* path, int32_t* codes,
                        uint32_t capacity) try {
    if (!path) throw std::invalid_argument("invalid WAV path");
    return encode_wav(model,std::filesystem::path(reinterpret_cast<const char8_t*>(path)),codes,capacity);
} catch(const std::exception& e) { failed(e.what()); return 0; }
  catch(...) { failed("invalid WAV path"); return 0; }

uint32_t fd3_encode_wav_memory(const fd3_model* model, const uint8_t* wav, uint32_t bytes,
                               int32_t* codes, uint32_t capacity) {
    if (!wav || !bytes) { failed("missing WAV data"); return 0; }
    return encode_wav(model,std::span<const uint8_t>(wav,bytes),codes,capacity);
}

int fd3_set_references(fd3_model* model, const fd3_reference* refs, uint32_t count) try {
    if (!model || (count && !refs) || count>8192) return failed("invalid reference list");
    Operation use(*model);
    std::vector<fd3::Reference> next;
    uint32_t remaining=8192;
    for (uint32_t i=0;i<count;++i) {
        auto& src=refs[i];
        if (!src.transcript || !src.codes || !src.frames || src.frames>remaining)
            return failed("expected transcript and 1..8192 total reference frames");
        remaining-=src.frames;
        auto& target=next.emplace_back();
        target.transcript=src.transcript;
        target.codes.resize(src.frames);
        const int32_t* input=src.codes;
        for (auto& frame : target.codes)
            for (int& code : frame) {
                code=*input++;
                if (code<0 || code>=4096) return failed("reference code outside 0..4095");
            }
    }
    if (count) model->resources->tokenizer.encode("<|speaker:0|>",next);
    model->references.swap(next);
    error_text[0]=0;
    return FD3_OK;
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("invalid reference"); }

uint32_t fd3_prompt_rows(const fd3_model* model, const char* text) try {
    if (!model) throw std::invalid_argument("missing session");
    Operation use(*model);
    auto rows=model->resources->tokenizer.encode(text,model->references).tokens.size();
    error_text[0]=0;
    return static_cast<uint32_t>(rows);
} catch(const std::exception& e) { failed(e.what()); return 0; }
  catch(...) { failed("tokenization failed"); return 0; }

uint32_t fd3_sibling_mib(uint32_t positions) {
#ifdef FD3_CUDA
    if (positions && positions<=12288) return fd3::Hybrid::sibling_mib(positions);
#else
    (void)positions;
#endif
    return 0;
}

int fd3_cuda_auto(fd3_model* model, fd3_cuda_plan* plan) {
    return fd3_cuda_auto_ex(model, plan, 0);
}
int fd3_cuda_auto_ex(fd3_model* model, fd3_cuda_plan* plan, uint32_t feedback) try {
    if (feedback & ~uint32_t(FD3_PLAYBACK|FD3_OBSERVE|FD3_BALANCE|FD3_GUARD_L2|FD3_KV_LEASE|FD3_CACHE_TEXT|FD3_ELASTIC|FD3_UNIFORM_SLOTS|FD3_TIME_EXPERTS)) return failed("unknown feedback flag");
    if (!model || !plan || plan->size!=sizeof(*plan) || plan->tower>1 ||
        !plan->positions || plan->positions>12288 || !plan->sessions)
        return failed("invalid automatic CUDA plan");
#ifdef FD3_CUDA
    Operation use(*model);
    if (model->hybrid) return failed("automatic placement requires a fresh session");
    model->hybrid=fd3::Hybrid::automatic(model->resources->weights,*plan,feedback);
    model->hybrid->prefixes=model->resources->prefixes;
    error_text[0]=0;
    return FD3_OK;
#else
    return failed("built without FD3_CUDA");
#endif
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("automatic CUDA placement failed"); }

int fd3_cuda_tune(fd3_model* model,unsigned op,const uint32_t* config,uint32_t length,double* value) try {
    if (!model || !value || op>18 || !config || length!=8 || !config[0] || !config[1] || !config[7])
        return failed("invalid tuning request");
#ifdef FD3_CUDA
    Operation use(*model);
    if (!model->hybrid) return failed("CUDA placement required");
    *value=model->hybrid->tune(op,config);
    return FD3_OK;
#else
    return failed("built without FD3_CUDA");
#endif
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("expert tuning failed"); }

int fd3_cuda_expert_profile(fd3_model* model, const uint32_t* counts, uint32_t length) try {
    if (!model || !counts || length!=40*256) return failed("expected 40 x 256 expert counts");
#ifdef FD3_CUDA
    Operation use(*model);
    if (!model->hybrid) return failed("configure CUDA before ranking experts");
    model->hybrid->rank_experts({counts,length});
    error_text[0]=0;
    return FD3_OK;
#else
    return failed("built without FD3_CUDA");
#endif
} catch(const std::exception& e) { return failed(e.what()); }
  catch(...) { return failed("expert profile setup failed"); }

static int speak(const fd3_model* model, const char* text, const fd3_options* opt,
                 fd3_sink sink, void* context, std::vector<fd3::Reference>* references) try {
    error_text[0] = 0;
    if (!model || !sink || !opt || opt->size != sizeof(*opt)) return failed("invalid fd3_speak arguments");
    if (opt->sampling < FD3_STANDARD || opt->sampling > FD3_RAS) return failed("invalid sampling mode");
    Operation use(*model);
    auto& resources=*model->resources;
    auto prompt=resources.tokenizer.encode(text,model->references);
    fd3::Request request{std::move(prompt.tokens), opt->seed, opt->max_frames,
        {static_cast<fd3::Mode>(opt->sampling), opt->temperature, opt->top_k, opt->top_p, opt->epsilon},std::move(prompt.audio),prompt.prefix};
    std::vector<fd3::Reference> next;
    if (references) {
        auto& ref=next.emplace_back();
        ref.transcript=text;
        request.capture=&ref.codes;
    }
    std::ofstream trace;
    if (opt->trace_path) {
        auto path = std::filesystem::path(reinterpret_cast<const char8_t*>(opt->trace_path));
        trace.exceptions(std::ios::failbit | std::ios::badbit);
        fd3::create_output(trace,path);
    }
    Threads threads;
    fd3::Sink output = [&](std::span<const int16_t> pcm) {
        return sink(pcm.data(), static_cast<uint32_t>(pcm.size()), context) != 0;
    };
    auto log = opt->trace_path ? &trace : nullptr;
    auto reason =
#ifdef FD3_CUDA
        model->hybrid ? model->hybrid->run(resources.weights, request, output, log) :
#endif
        fd3::generate(resources.weights, request, output, log);
    if (opt->trace_path) {
        trace << "finish " << (reason == fd3::Finish::eos ? "eos" :
                 reason == fd3::Finish::limit ? "length" : "cancelled") << '\n';
        trace.close();
    }
    if (references && reason == fd3::Finish::eos && !next.front().codes.empty()) {
        resources.tokenizer.encode("<|speaker:0|>",next);
        references->swap(next);
    }
    error_text[0] = 0;
    return reason == fd3::Finish::eos ? FD3_OK :
           reason == fd3::Finish::limit ? FD3_LIMIT : FD3_CANCELLED;
} catch (const std::exception& e) {
    return failed(e.what());
} catch (...) {
    return failed("generation failed");
}

int fd3_speak(const fd3_model* model, const char* text, const fd3_options* opt,
              fd3_sink sink, void* context) {
    return speak(model,text,opt,sink,context,nullptr);
}

int fd3_speak_and_reference(fd3_model* model, const char* text, const fd3_options* opt,
                            fd3_sink sink, void* context) {
    return speak(model,text,opt,sink,context,model ? &model->references : nullptr);
}
}
