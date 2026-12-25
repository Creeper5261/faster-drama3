# faster-drama3

面向个人电脑的 Drama-3 流式语音推理引擎。C++20 执行模型，Rust 静态库负责分词。提供 CPU 参考路径和 NVIDIA CUDA 混合路径，运行时无需 Python 或其他推理框架。

**当前是工程预览版。** 在 RTX 4060 Laptop 8 GB 上测过完整 256 专家模型。低显存配置仍需主存承载全部专家。4 GiB 指测试机上相对桌面空闲状态的显存增量，不能据此保证在 4 GB 显卡上运行。详见 [实测与 audio.cpp 对照](docs/benchmark.md)。

## 从源码运行

以下命令面向 Linux / WSL2 x86-64。准备 CMake ≥3.20、支持 C++20 的编译器、OpenMP、Rust stable 和 Cargo。CPU 需要 AVX2、FMA 和 F16C。首次构建需要获取 Cargo.lock 锁定的依赖。CUDA 路径还需要支持 C++20 的 NVCC、cuBLAS 和匹配的驱动。示例架构 89 对应测试机，其他显卡应按实际计算能力调整。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFD3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/dist"
export LD_LIBRARY_PATH="$PWD/dist/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

仅使用 CPU 时换一个构建目录，省去两个 CUDA 选项，并在运行时省去所有 GPU 和流水线参数。CPU 路径用于功能核对。原生 Windows CUDA 性能尚未验收。

### 准备模型

自行提供有权使用的单文件 GGUF v3。当前加载器要求 `general.architecture=audiocpp`、`audiocpp.model_spec.family=fish_drama3`、模型描述版本 1、张量映射、内嵌 tokenizer.json 和音频解码器。CUDA 还校验投影格式及维度。标准 safetensors 或其他 GGUF 布局不能直接加载。仓库不附权重或转换器。EP4 是基准所用的微调模型，正常使用不要求微调。

```sh
export MODEL=./models/drama3.gguf
dist/bin/fd3-inspect "$MODEL"
dist/bin/faster-drama3 --help
```

### 连续生成

在同一进程传入多条文本，首句校准专家缓存，后续请求复用模型。下例会写出 `sample.wav` 和 `sample-2.wav`，已有输出不会被覆盖。

```sh
OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=150000 OMP_NUM_THREADS=8 \
dist/bin/faster-drama3 -m "$MODEL" --cuda --compact-tower \
  --cpu-layers 40 --slots 7 --adaptive-slots --cache-prefix \
  --batch-prefill --pipeline --async-dac --short-packets \
  --seed 17 --max-frames 320 \
  -t '你好，今天想聊点什么？' -t '下雨了，出门记得带伞。' -o sample.wav
```

- `--slots 7 --adaptive-slots` 给 40 层共 280 个驻留槽。移除 `--adaptive-slots` 后改为每层固定 7 个。预算宽松时可试每层固定 40 个，显存需求会上升。
- `--vram-mib` 限制内部计划估算，不能限制驱动和桌面占用。遇到预算不足，优先降低槽数。设为 0 槽时移除动态分配参数。
- `--preload` 在打开时预读模型。`--pcm` 和 `--trace` 追加输出原始 PCM 和诊断轨迹。性能测试关闭追踪。
- `--max-frames` 是停止上限，320 帧约 14.86 秒。长句提前截断时检查结束原因并提高上限，注意上下文扩大可能重建 CUDA 状态。

## 开发入口

| 需要了解的内容 | 入口 |
|---|---|
| 35B 模型的逐帧计算量、显存与实时预算 | [性能原理](docs/performance.md) |
| 模型执行顺序、CPU/GPU 分工和缓存 | [运行时架构](docs/runtime.md) |
| C 接口、PCM 回调和可编译示例 | [流式接入](docs/streaming.md) |
| 复测方法、计时边界和未达目标 | [Benchmark](docs/benchmark.md) |
| 历史调度方案 | [audio.cpp 复盘](docs/audio-cpp.md) |
| 验收与待办 | [TODO](TODO.md) |

本仓库自有代码采用 [MIT](LICENSE)。第三方依赖、模型和生成内容各自适用其授权条款。
