# 语音生成测速

[English](benchmark.md) · [按显卡查实测](hardware.md) · [首页性能实测](../README.zh-CN.md#性能实测) · [运行配置](runtime.md)

## 本地测速

完成[快速开始](../README.zh-CN.md#快速开始)后，在可写目录运行下列命令。第一条测单路，第二条测两个客户端共享一个模型和 4 GiB 显存预算。要做对照，请在显卡空闲时依次运行。

```sh
fd3 bench -m drama-3 --vram 4G --compact-tower --positions 512 --brief --community fd3-bench.md
fd3 bench -m drama-3 --vram 4G --compact-tower --positions 512 --brief --sessions 2 --clients 2 --community fd3-bench-dual.md
```

每条命令都会启动并关闭自己的本地服务。再次测试请换一个报告文件名。已有 GGUF 可把 `drama-3` 换成文件路径。使用 RC4 的用户可在源码根目录运行 [`python bench/community.py`](../bench/community.py)。

### 分享结果

1. 打开生成的 Markdown 报告，检查硬件、驱动、内存、模型和运行库指纹以及测试结果。命令只写本地文件。
2. [新建 GitHub Issue](https://github.com/Creeper5261/faster-drama3/issues/new?title=%5BBench%5D%20)，标题可用 `[Bench] RTX 5070 · Windows · 4 GiB`。在正文粘贴完整报告，多档配置可以放在同一条 Issue。
3. 补充安装方式、非默认参数和可能影响结果的条件，例如电池供电、其他 GPU 负载、模型是否在 Windows 挂载盘。源码构建请尽量注明提交号。请勿上传本机路径、凭据、录音、权重或原始 JSON。

愿意提 PR 的话，只需在[共享硬件表](hardware.md)里填一次。中英文文档都引用这张表。

硬件读数显示 `n/a` 时，可手动补充已知信息。测试失败时请附去掉个人路径的命令和最后一条报错。显存不足时请注明会话数、可用和所需的 MiB。失败的测试没有吞吐成绩。

### 三个阶段

`--community` 自动启用 `--phases`。[测速客户端](../python/faster_drama3/_benchmark.py)默认向同一会话池发起 13 次 HTTP 请求。标准负载 `bilingual-v1` 包含两句中文和一句英文，使用紧凑 Tower、512 个位置、默认音色、种子 17、温度 0.7、top-k 30 和 top-p 0.7。

| 阶段 | 默认请求数 | 测量内容 |
|---|---:|---|
| Cold 冷启动 | 1 | 从进程启动到首包与攒够 200 ms 音频，包含模型加载和校准 |
| Warm 预热 | 6 | 三句各跑两轮，包含第二、三句首次出现的开销 |
| Hot 热态 | 6 | 保持同一会话池，再跑相同两轮 |

Cold 保留操作系统文件缓存。Cold 的墙钟耗时和总吞吐包含启动时间，表内首包、起播和整句从 HTTP 请求开始计时。要看从启动到听见声音前需等多久，请看报告单列的 **From start**。每条请求都要正常到达 EOS，同一轮测试中重复输入的 PCM 校验值必须相同。

| 目的 | 选项 |
|---|---|
| 更换显存预算 | `--vram 6G --community fd3-bench-6g.md` |
| Warm、Hot 各测 9 次 | `--repeat 3` |
| 自定义测试文本 | 每句传一次 `-t "测试台词"`，报告会标为 `custom` |
| 指定采样的显卡 | `--observe-gpu 0` 仅设置监测的物理显卡编号，CUDA 执行设备不变 |
| 保存本地诊断记录 | `--report fd3-bench-local.json` 包含逐包计时、PCM 校验值和资源采样，请与 Markdown 文件分开命名 |

不需要 Markdown 时也可以单用 `--phases`。三阶段测速需要通过 `-m` 创建独立的常驻运行时。已有服务可使用下文的[经典测速](#经典测速)。

## 指标说明

单人实时播放先看 **Ready** 和 **Stalled**。批量配音可在相同并发数下比较 **Aggregate**。例如双路 4× 表示两路合计每秒输出 4 秒语音。

| 报告列 | JSON 字段 | 计算方式 |
|---|---|---|
| First PCM | `first_ms` | 请求开始到收到第一段非空音频 |
| Ready | `ready_ms` | 攒够 8,820 个采样点（200 ms）的时间，更短的片段取完成时间 |
| Whole | `whole_x` | 总音频时长除以各请求耗时之和，含排队 |
| Steady | `steady_x` | 各条音频扣除首包后的总时长除以各条首尾包间隔之和。任一条只有一包时无此值 |
| Aggregate | `throughput_x` | 本阶段所有客户端的总音频时长除以实际经过的时间 |
| Stalled | `stalled_requests` | 模拟起播缓冲为 200 ms 时，至少一次耗尽缓冲的请求数 |

[播放模拟](../python/faster_drama3/_playback.py)按 44.1 kHz 计算，不计音频设备延迟。只有 6 或 9 条请求时，按最近秩法计算的 P95 就是最慢一次。

核对**显存预算**时，请同时看申请值、实际限制、规划估算与整卡显存增量。首路校准后，若剩余会话无法建立，会话池最多再试两次，减少专家槽位，保持会话数、上下文长度和 Tower 精度。重试计入启动时间。当前原生库会报告空闲显存和包含预留量的需求值，RC4 只报告拒绝创建。

**资源采样**间隔约为 200 ms，可能漏掉短时峰值。CPU 和驻留内存为进程读数，可用内存和磁盘读取为系统读数。整卡增量取采样峰值减加载前基线，含其他程序的变化。客户端通过 `nvidia-smi` 监测单张显卡，缺失值显示为 `n/a`。WSL 显示虚拟机可见的内存。

### WSL 2 与模型位置

FD3 默认[内存映射模型](../src/model.cpp)。从 Windows 挂载盘读取 GGUF 时，Linux 文件缓存中缺失的页面需要跨系统获取。第一次命中新专家或内存压力导致缓存被回收时，都可能再次读取。

保留同一 WSL 2 环境、权重和参数，分别测试 Windows 挂载盘（常见为 `9p`）和 Linux 文件系统（常见为 `ext4`）。换文件名再按相反顺序测一次。若从启动到首包的差距很大，但 Hot 稳态和卡顿接近，可以优先排查加载开销。WSL 内的磁盘计数可能漏掉 Windows 一侧的读取。

用 `findmnt -n -o FSTYPE -T model.gguf` 查看文件系统，分享类型即可。[微软的 WSL 文件存放建议](https://learn.microsoft.com/zh-cn/windows/wsl/filesystems#file-storage-and-performance-across-file-systems)也建议将文件放在运行工具的系统内。

## 专家量化对照

[RTX 4060 Laptop 单双路实测](hardware.md#rtx-4060-laptop) · [RTX 4090 单双路实测](hardware.md#rtx-4090)

Q4_K 和 Q8_0 都保留每层 256 个路由专家，每个位置选 8 个。两种格式生成的时长不同，倍率按各自实际输出计算。以下对照只衡量推理性能。

- **4060 Laptop** 在 Windows 和 WSL2 上各测 4、6 GiB，使用同一版引擎 `6eee1e8`、同一基座、15 位专家激活与默认校准，驱动为 617.42。每组独立启动，保留系统文件缓存。400 次请求全部正常结束。同系统、同格式、同输入在不同预算、并发和重复次数下的 PCM 与分包长度一致。Hot 单路均无卡顿，双路 Q8_0 在 6 GiB 仍可能耗尽缓冲。
- **4090** 在 Linux 上使用 22 GiB 预算，共测 100 次请求。模型先放入主存并核验 SHA-256，Hot 不计准备和加载时间。Q4_K 每层专家全部驻留显卡，Q8_0 单路平均驻留 148 个，双路 147 个，其余由 CPU 执行。Hot 单路平均使用 1.79 和 10.71 个 CPU 核心。两种格式的 Hot 均无卡顿。

复现时按[模型说明](runtime.md#q8_0-routed-experts)准备两种模型，在下列命令中分别使用 `-m drama-3` 和 `-m drama-3-q8`，将显存预算替换为对应档位。这里用 `--repeat 4`，Warm 和 Hot 各测 12 次请求。

```sh
fd3 bench -m drama-3-q8 --vram 4G --compact-tower --positions 512 --sessions 1 --clients 1 --repeat 4 --seed 17 --phases --brief
fd3 bench -m drama-3-q8 --vram 4G --compact-tower --positions 512 --sessions 2 --clients 2 --repeat 4 --seed 17 --phases --brief
```

## 经典测速

省略 `--phases` 和 `--community` 时，`fd3 bench` 单独给一次预热计时，再统计后续请求。默认文本与 `bilingual-v1` 不同。连接已有服务可用 `fd3 bench --port 8000 --brief`，将端口换成实际端口。

## 历史实测

下列记录保留各自的测试方法和原表。

- **RTX 5070** · [RC1 本地 HTTP](benchmark.md#rc1-local-http) · [单路额外预热](benchmark.md#rc1-single-session-warm-up-check) · [RC4 与内存频率对照](benchmark.md#rc4-follow-up-at-ddr4-3200)。RC4 的 SDK 实验分别额外预热零、一、三句，单路列是稳态，双路列是总吞吐。10 GiB 双路有多次未能创建第二个会话。
- **4060 Laptop 与 4090** · [早期基座数据](benchmark.md#historical-base-model-measurements) · [参考前缀复用](benchmark.md#what-changes-with-a-reference) · [双路并发](benchmark.md#what-changes-with-two-clients)。这批原生接口测试使用种子 17、901、17，链接中保留了当时的测量条件。
