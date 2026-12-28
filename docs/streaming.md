# Streaming PCM from C

Use the [C ABI](../include/fd3.h) to keep a model open across utterances. This example accepts a GGUF path followed by one or more UTF-8 lines. It writes mono 44.1 kHz signed 16-bit PCM to stdout with no silence between lines.

```c
#include "fd3.h"
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static int sink(const int16_t *pcm, uint32_t count, void *ctx) {
    return fwrite(pcm, sizeof *pcm, count, (FILE *)ctx) == count;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) return 1;
#endif
    fd3_options opt;
    if (argc < 3 || fd3_version() != FD3_ABI_VERSION) return 1;
    if (fd3_defaults(&opt, sizeof opt) != FD3_OK) return 1;
    opt.max_frames = 320;
    fd3_model *model = fd3_open(argv[1]);
    if (!model) {
        fprintf(stderr, "%s\n", fd3_error());
        return 1;
    }
    fd3_cuda_plan plan = {0};
    plan.size = sizeof plan;
    plan.positions = 512;
    plan.sessions = 1;
    plan.vram_mib = 4096;
    plan.tower = FD3_COMPACT_TOWER;
    int rc = fd3_cuda_auto(model, &plan);
    for (int i = 2; rc == FD3_OK && i < argc; ++i)
        rc = fd3_speak(model, argv[i], &opt, sink, stdout);
    if (rc == FD3_ERROR) fprintf(stderr, "%s\n", fd3_error());
    else if (rc != FD3_OK) fprintf(stderr, "Generation stopped (%d)\n", rc);
    fd3_close(model);
    return fflush(stdout) == 0 && rc == FD3_OK ? 0 : 1;
}
```

On Linux, after the [CUDA build](../README.md#build-from-source), save the example as `example.c` and run from the repository root.

```sh
cc -std=c11 -Iinclude example.c -Lbuild -lfd3_api -o example
LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH" ./example drama3.gguf "Hello." "One more take." > out.pcm
ffplay -nodisp -autoexit -f s16le -ar 44100 -ac 1 out.pcm
```

- `count` is a sample count. The pointer is valid only during the callback. Copy samples to a bounded queue if another thread consumes them.
- The callback runs synchronously. Return zero to cancel. A slow consumer delays the request.
- `FD3_LIMIT` means the frame cap was reached. `FD3_CANCELLED` means the sink stopped the stream. Both can leave partial audio.
- Read `fd3_error()` on the calling thread before the next API call. Keep the handle alive until generation returns. Use one request at a time per handle.
