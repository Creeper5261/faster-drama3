#include "fd3.h"
#include <stdio.h>
#include <string.h>

static int cancel(const int16_t* pcm, uint32_t n, void* state) {
    if (pcm && n == 2048) ++*(int*)state;
    return 0;
}
int main(int argc, char** argv) {
    fd3_options opt;
    if (fd3_version() != FD3_ABI_VERSION ||
        fd3_defaults(&opt, 1) != FD3_ERROR || !strlen(fd3_error()) ||
        fd3_defaults(&opt, sizeof opt) != FD3_OK || opt.top_k != 30 ||
        fd3_open(NULL) || !strlen(fd3_error()) ||
        fd3_open_preloaded(NULL) || !strlen(fd3_error()) ||
        fd3_cuda(NULL, 40, 0, 0, 0) != FD3_ERROR ||
        fd3_speak(NULL, NULL, &opt, NULL, NULL) != FD3_ERROR) return 1;
    fd3_close(NULL);
    if (argc == 1) return 0;
    fd3_model* model = fd3_open(argv[1]);
    if (!model) {
        fprintf(stderr, "%s\n", fd3_error());
        return 2;
    }
    int calls = 0;
    if (argc>2 && !strcmp(argv[2],"--cuda")) {
        opt.max_frames=16;
        if (fd3_cuda(model, 41, 0, 0, 0)!=FD3_ERROR ||
            fd3_cuda(model, 30, 7, 0, 0)!=FD3_ERROR ||
            fd3_cuda(model, 40, 0, 1, 0)!=FD3_OK ||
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
    fd3_close(model);
    printf("bad=%d first=%d second=%d callbacks=%d\n", bad, first, second, calls);
    return !(bad == FD3_ERROR && first == FD3_CANCELLED && second == FD3_CANCELLED && calls == 2);
}
