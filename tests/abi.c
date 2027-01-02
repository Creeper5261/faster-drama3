#include "fd3.h"
#include <stdio.h>
#include <string.h>

static int cancel(const int16_t* pcm, uint32_t n, void* state) {
    if (pcm && n == 2048) ++*(int*)state;
    return 0;
}
struct sample {
    int16_t pcm[24*2048];
    unsigned n, stop;
};
static int collect(const int16_t* pcm, uint32_t n, void* state) {
    struct sample* s = state;
    if (!pcm || !n || n>24*2048-s->n) return 0;
    memcpy(s->pcm+s->n, pcm, n*sizeof(*pcm));
    s->n+=n;
    return !s->stop || s->n<s->stop;
}

// Exercise a multi-chunk prompt, interrupted asynchronous delivery, and
// reuse after cancellation on the original sampling and packet schedule.
static int schedule_test(fd3_model* m, fd3_options opt) {
    const char* text="After a long journey through the mountains we could finally see the city. "
                     "The sun was setting, and all the lights along the river were turning on. "
                     "We stopped for a moment to listen to the wind.";
    struct sample reference={0}, interrupted={0}, replay={0};
    opt.max_frames=24;
    opt.seed=17;
    interrupted.stop=9*2048;
    unsigned policy=FD3_BATCH_PREFILL|FD3_CACHE_PREFIX|FD3_PIPELINE|FD3_ASYNC_DAC;
    if (fd3_cuda_ex(m,40,1,0,1,256)!=FD3_ERROR ||
        fd3_cuda_ex(m,40,1,0,1,FD3_PACED_PACKETS)!=FD3_ERROR ||
        fd3_cuda_ex(m,39,8,0,1,FD3_L2_PREFETCH)!=FD3_ERROR ||
        fd3_cuda_ex(m,39,8,0,1,FD3_ADAPTIVE_SLOTS)!=FD3_ERROR ||
        fd3_cuda_ex(m,40,0,0,1,FD3_ADAPTIVE_SLOTS)!=FD3_ERROR ||
        fd3_cuda_ex(m,40,1,0,1,FD3_CACHE_PREFIX)!=FD3_ERROR ||
        fd3_speak(m,text,&opt,collect,&reference)!=FD3_LIMIT ||
        fd3_cuda_ex(m,40,0,0,1,policy|FD3_L2_PREFETCH)!=FD3_OK ||
        fd3_speak(m,text,&opt,collect,&interrupted)!=FD3_CANCELLED ||
        fd3_speak(m,text,&opt,collect,&replay)!=FD3_LIMIT) return 0;
    return interrupted.n==interrupted.stop && replay.n==reference.n && replay.n==24*2048 &&
           !memcmp(reference.pcm,interrupted.pcm,interrupted.n*sizeof(int16_t)) &&
           !memcmp(reference.pcm,replay.pcm,replay.n*sizeof(int16_t));
}

int main(int argc, char** argv) {
    fd3_options opt;
    if (fd3_version() != FD3_ABI_VERSION || fd3_reusable(NULL) || fd3_expert_format(NULL) ||
        fd3_defaults(&opt, 1) != FD3_ERROR || !strlen(fd3_error()) ||
        fd3_defaults(&opt, sizeof opt) != FD3_OK || opt.top_k != 30 ||
        fd3_fork(NULL) || !strlen(fd3_error()) ||
        fd3_prompt_rows(NULL, "a") || !strlen(fd3_error()) ||
        fd3_prefix_cache_reset(NULL,0)!=FD3_ERROR ||
        fd3_prefix_cache_stats(NULL,NULL)!=FD3_ERROR ||
        fd3_cuda_auto(NULL, NULL) != FD3_ERROR || !strlen(fd3_error()) ||
        fd3_cuda_tune(NULL, 0, NULL, 0, NULL)!=FD3_ERROR ||
        fd3_cuda_expert_profile(NULL, NULL, 0)!=FD3_ERROR ||
        fd3_open(NULL) || !strlen(fd3_error()) ||
        fd3_open_preloaded(NULL) || !strlen(fd3_error()) ||
        fd3_cuda_ex(NULL,40,0,0,1,0)!=FD3_ERROR ||
        fd3_cuda(NULL, 40, 0, 0, 0) != FD3_ERROR ||
        fd3_speak_and_reference(NULL, NULL, &opt, NULL, NULL) != FD3_ERROR ||
        fd3_speak(NULL, NULL, &opt, NULL, NULL) != FD3_ERROR) return 1;
    fd3_close(NULL);
    if (argc == 1) return 0;
    fd3_model* model = fd3_open(argv[1]);
    if (!model) {
        fprintf(stderr, "%s\n", fd3_error());
        return 2;
    }
    if (!fd3_expert_format(model)) {
        fd3_close(model);
        return 2;
    }
    int calls = 0;
    if (argc>2 && !strcmp(argv[2],"--cuda")) {
        opt.max_frames=16;
        if (fd3_cuda(model, 41, 0, 0, 0)!=FD3_ERROR ||
            fd3_cuda(model, 30, 7, 0, 0)!=FD3_ERROR ||
            fd3_cuda(model, 40, 0, 1, 0)!=FD3_OK ||
            fd3_fork(model) || !strlen(fd3_error()) ||
            fd3_speak(model, "Hello.", &opt, cancel, &calls)!=FD3_ERROR ||
            !strstr(fd3_error(), "CUDA plan needs") || calls ||
            fd3_cuda(model, 40, 0, 0, FD3_COMPACT_TOWER)!=FD3_OK) {
            fprintf(stderr, "CUDA budget or configuration check failed: %s\n",fd3_error());
            fd3_close(model);
            return 3;
        }
    }
    int bad = fd3_speak(model, "<|speaker:16|>", &opt, cancel, &calls);
    int first = fd3_speak(model, "Hello.", &opt, cancel, &calls);
    int second = fd3_speak(model, "Hello.", &opt, cancel, &calls);
    int checked=argc<=2 || strcmp(argv[2],"--cuda") || schedule_test(model,opt);
    if (!checked) fprintf(stderr,"CUDA replay failed: %s\n",fd3_error());
    fd3_close(model);
    printf("bad=%d first=%d second=%d callbacks=%d\n", bad, first, second, calls);
    return !(checked && bad == FD3_ERROR && first == FD3_CANCELLED && second == FD3_CANCELLED && calls == 2);
}
