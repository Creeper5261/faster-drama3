# 用 C 接入流式语音

依据 [fd3.h](../include/fd3.h) 的 ABI 1。按 [构建说明](../README.md) 安装后，把下面的代码保存为 `example.c`。命令行第一个参数是模型，其余每个参数是一句 UTF-8 文本。各句共用一个模型句柄，PCM 顺序写到标准输出，句间不插入静音。

```c
#include "fd3.h"
#include <stdio.h>

static int sink(const int16_t *pcm, uint32_t count, void *ctx) {
    return fwrite(pcm, sizeof *pcm, count, (FILE *)ctx) == count;
}

int main(int argc, char **argv) {
    fd3_options opt;
    if (argc < 3 || fd3_version() != FD3_ABI_VERSION) return 1;
    if (fd3_defaults(&opt, sizeof opt) != FD3_OK) return 1;
    opt.max_frames = 320;
    opt.seed = 17;
    opt.temperature = opt.top_p = 0.7f;
    opt.top_k = 30;
    fd3_model *m = fd3_open(argv[1]);
    if (!m) {
        fprintf(stderr, "%s\n", fd3_error());
        return 1;
    }
    int rc = fd3_cuda_ex(m, 40, 7, 0, FD3_COMPACT_TOWER,
        FD3_CACHE_PREFIX | FD3_BATCH_PREFILL | FD3_PIPELINE |
        FD3_ASYNC_DAC | FD3_SHORT_PACKETS | FD3_ADAPTIVE_SLOTS);
    for (int i = 2; rc == FD3_OK && i < argc; ++i)
        rc = fd3_speak(m, argv[i], &opt, sink, stdout);
    if (rc == FD3_ERROR) fprintf(stderr, "%s\n", fd3_error());
    fd3_close(m);
    return fflush(stdout) == 0 && rc == FD3_OK ? 0 : 1;
}
```

```sh
cc -std=c11 -I dist/include example.c -L dist/lib -lfd3_api -o example
LD_LIBRARY_PATH="$PWD/dist/lib:$LD_LIBRARY_PATH" ./example "$MODEL" '你好。' '我们走吧。' > out.pcm
ffplay -nodisp -autoexit -f s16le -ar 44100 -ac 1 out.pcm
```

## 集成时要处理的边界

- Linux / WSL2 示例输出单声道有符号 16 位裸 PCM。回调的 `count` 是样本数，每秒 44100 个。分包大小会变化，缓冲只在回调期间有效。播放端用有界队列复制数据，慢回调会拖长请求。
- 回调返回非零继续，返回零取消。不要让异常穿过 C 接口。`fd3_speak` 同步返回。每个句柄串行使用，最后一次调用返回后再关闭。
- `FD3_OK` 表示正常结束。`FD3_LIMIT` 表示达到帧上限，已有音频可能不完整。`FD3_CANCELLED` 表示接收方中止。`FD3_ERROR` 时立即读取线程局部的 `fd3_error()`，同线程下一次 API 操作可能使它失效。
- CPU 模式将整个 `fd3_cuda_ex` 初始化语句改为 `int rc = FD3_OK;`。CUDA 示例的第四个参数 0 采用可用显存减安全余量，不能保证 4 GiB 硬上限。首句负责校准，后续请求复用状态，详见[运行时](runtime.md)。
- 需要音频文件时优先使用 CLI 写 WAV。测首包时在第一次回调入口读取单调时钟，避免把播放器缓冲和文件写入计入推理。
