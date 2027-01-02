# faster-drama3

[English](README.md) · **简体中文**

**RTX 4060 Laptop 用 4 GiB 显存预算跑 Fish Audio Drama-3，单路稳态达到 2.06 倍实时。**

单张 RTX 4090 上，八路并发共享一份模型，总吞吐最高达到 **17.09 倍实时**。

通过 CLI、Python SDK 或 [OpenAI 兼容语音接口](#接入已有应用)使用，无需安装 PyTorch 或 CUDA Toolkit。

## 为什么能跑这么快

- **每层只算选中的 8 个专家。** 全部 256 个专家都可用。笔记本上，高频专家驻留 GPU，其余专家由 CPU 并行计算，省去逐帧搬运权重的开销。
- **拿到前两个码就启动下一帧。** C0 和 C1 就绪后，主干网络就能计算下一帧，同时 Tower 继续生成本帧的 C2–C9，解码器按帧顺序输出音频。
- **同一角色换台词，复用参考前缀。** 保持会话池运行，命中缓存后直接恢复参考音频和转写对应的计算状态，只需处理新台词。
- **多路生成共享一份模型。** 各路独立维护音色、历史和种子。显存能容纳全部专家时，还可开启动态批处理，把多路已经就绪的计算合并执行。

[技术详解 · 专家分配、跨帧流水线、前缀缓存与 GPU 批处理](docs/performance.md)

[双路示例](#双路共享权重) · [性能实测](#性能实测) · [一键测速](#一键测速与提交结果) · [Windows 0.1.2](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.2) · [HF 发行包与源码](https://huggingface.co/spaces/dat218/faster-drama3) · [PyPI](https://pypi.org/project/faster-drama3/) · [模型下载](https://huggingface.co/dat218/faster-drama3-GGUF) · [源码构建](#源码构建)

## 快速开始

```sh
pip install faster-drama3
```

推荐使用 Python 3.12 虚拟环境。Windows 需支持 CUDA 13 的 NVIDIA 驱动，Linux 需支持 CUDA 12 的驱动和 glibc 2.38 或更高版本。

需要 HTTP 服务时改用 `pip install "faster-drama3[server]"`。pip 会安装 NVIDIA 运行库，安装后可运行 `fd3 doctor --json` 检查环境。

使用 [**Windows 0.1.2 ZIP**](https://github.com/Creeper5261/faster-drama3/releases/download/v0.1.2/faster-drama3-0.1.2-win-x64.zip) 可直接解压并在根目录运行 `Setup.cmd`，然后在同一目录的 PowerShell 执行 `$env:Path = "$PWD\bin;$env:Path"` 即可使用以下 CLI 命令。Python SDK 需要安装 wheel。

任选一种方式将模型注册为 `drama-3`。

- **直接下载** — 执行 `fd3 model pull`，从 [Hugging Face](https://huggingface.co/dat218/faster-drama3-GGUF) 下载并校验模型。无需登录或设置令牌。中断后重复执行即可续传。
- **已有 GGUF** — 用实际文件路径执行 `fd3 model import "model.gguf"`。注册只记录路径，请保留原文件。
- **官方 FP8 权重** — 将索引、分片、配置、分词器和 codec.pth 放在同一目录，执行 `fd3 model import "official-folder" --resume`。中断后重复执行即可继续转换。

**可选 Q8_0** · 运行 `fd3 model pull drama-3-q8`，生成时用 `-m drama-3-q8` 切换。两个模型可以同时保留，只有路由专家的权重格式不同。默认的 `drama-3` 使用 Q4_K。[下载与转换](docs/runtime.md#q8_0-routed-experts)

可用 `fd3 model list --json` 检查注册结果，用 `FD3_HOME` 修改默认注册表与模型根目录（`~/.faster-drama3`）。

第二条命令可使用第一条生成的 WAV 测试克隆，也可替换为有使用权的单声道 44.1 kHz PCM16 WAV 和准确转写。

```sh
fd3 generate -m drama-3 -t "The last train leaves at seven." --auto --compact-tower --vram-mib 4096 --seed 17 -o first.wav
fd3 generate -m drama-3 -t "I saved you a seat." --ref-wav first.wav --ref-text "The last train leaves at seven." --auto --compact-tower --vram-mib 4096 --seed 17 -o clone.wav
```

## 双路共享权重

一份显存预算下，两句台词可以并行生成。两个会话共享模型权重，各自维护生成历史和采样状态，进度互不依赖。

```text
             Drama-3 共享权重
              /           \
   会话 A                   会话 B
   英文台词 + 种子 17        中文台词 + 种子 901
   train.wav               hurry.wav
```

注册好 `drama-3` 后，在没有这两个同名文件的目录里运行。先提交两条请求，再等待结果。

```python
from concurrent.futures import ThreadPoolExecutor
from faster_drama3 import cuda_pool

with cuda_pool("drama-3", positions=512, sessions=2,
               vram_mib=4096, compact_tower=True) as pool:
    with ThreadPoolExecutor(max_workers=2) as workers:
        a = workers.submit(pool.save, "The last train leaves at seven.", "train.wav", seed=17)
        b = workers.submit(pool.save, "我们还有五分钟，快走吧！", "hurry.wav", seed=901)
        print(a.result().name, b.result().name)
```

示例两路均使用默认音色。要分别指定角色，先用 `pool.register_voice(name, wav_bytes, transcript)` 注册各自的参考录音和转写，再在两次提交时分别传入对应的 `voice=name`。

## 启动服务与离线安装

```sh
fd3 plan -m drama-3 --positions 512 --vram 4G --compact-tower
```

`plan` 按 SDK 和服务示例的 512 个位置测试显存分配。CLI 根据提示词、参考和帧上限自动调整上下文，实际位置数与专家槽数请看 `cuda_auto`。下载超时可给 pip 增加 `--retries 8 --timeout 120`。离线部署时，在相同平台用 `python -m pip download "faster-drama3[server]" -d wheelhouse` 备齐依赖，再用 `python -m pip install --no-index --find-links wheelhouse "faster-drama3[server]"` 安装。

退出 Python 会话再启动服务。在另一个终端检查 `http://127.0.0.1:8000/health`，按[接入已有应用](#接入已有应用)请求 WAV。

```sh
fd3-server -m drama-3 --positions 512 --compact-tower --vram 4G
```

### 本地试听

Windows 和 Linux 的 Python 包以及 Windows 免安装版均内置试听页，启动上面的服务即可使用。

打开[本地试听页](http://127.0.0.1:8000/)，输入文字就能边生成边听，也可以下载 WAV。支持切换已注册音色，或临时使用一段 WAV 和对应的转写。

未开启参考目录时，将光标放到台词前，点**俏皮**就能插入 `[俏皮]`，也可以自己改写标签。点**换种子生成**再听一版。页面保留最近五条旧录音，点台词可恢复文本和种子，音色沿用当前选择。刷新前请下载想保留的 WAV。

输入 `[` 或 `<` 自动配对，按 ↑ ↓ 选择、Enter 或 Tab 补全、Esc 收起。展开**标签示例**，选中一句话后点耳语示例，可插入 `<whisper>这句话</whisper>`。参见 [Fish Audio 官方演示](https://huggingface.co/spaces/fishaudio/Drama-3)和[说话人编号](https://huggingface.co/fishaudio/drama-3)。

Windows 整合包默认打开配音工作台。手动启动服务时可加 `--preview-library ./voices`。点左侧**上传音频**，试听并核对原话后点**保存并使用**。升级时保留私人录音目录 `voices/`，分享整合包时请移除它。

- **裁剪参考**。将音频或视频拖入页面，在波形上点选起点或输入起止秒数，试听选段。浏览器在本机解码，只把选段交给服务。源文件上限 128 MiB、10 分钟，选段最长 30 秒。格式支持取决于浏览器，无法打开时可改用 WAV。
- **上传文件夹**。在左侧「参考音频」上传，每段最长 30 秒。可按台词、目录或文件名搜索，点 ▶ 试听。优先读取同名 UTF-8 的 `.txt` 或 `.lab`。也可以先点「导入标注」，选择每行包含 `audio` 和 `text` 的 JSONL，例如 `{"audio":"角色/01.wav","text":"早上好！"}`，再上传「角色」文件夹。
- **后台转写**。启用 `--asr` 后，缺少原文的录音会排队转写，点击试听可优先处理。文件上传完成后可关闭页面，重启服务后打开页面继续转写。转写时可以追加上传。「停止导入」在当前文件完成后停止本页所有待导入批次。「暂停转写」在当前录音完成后暂停整个工作台的转写队列，点击「继续转写」即可恢复。暂停状态保留到服务重启。重选文件夹可按文件续传，同路径同内容的录音沿用已有记录和校对结果，同名但音频不同的文件需要改名。
- **长参考缓存**。工作台按录音和实际截断帧数保存片段及对应原话，重启后可复用，删除录音会一并删除片段。配音要转写新片段时，当前转写完成后优先处理，再继续后台队列。
- **导入重试**。文件夹或多文件导入遇到网络中断或服务暂时繁忙时，先处理剩余文件，再对失败项最多重试三轮。仍有失败时可点「重试失败项」。刷新页面后请重选原文件夹。
- **标签示例**。选中台词中的几个字，点击左侧的「耳语」「放慢」或「强调」。例如选中“今天”再点「强调」，编辑器会填入 `<emphasis>今天</emphasis>`。单击台词里的标签选中整枚标签，按退格键或 Delete 删除。删除任一端的成对标签会保留中间的台词。双击标签可逐字编辑，按 Esc 退出。
- **管理标签**。在「表达控制」里新建分组和快捷标签，点标签可插入台词。参考音频区有独立的「管理标签」，用于按标签筛选或整理录音。点 ▶ 可试听并勾选标签，或手填多个词并用空格分隔。参考标签不会写入模型提示。两套分组都保存在本机参考目录中。
- **目录备注和原话**。用「目录备注」设置可搜索的角色别名，不改原路径。点录音旁的「编辑」校对原话和语气。台词本连续对话按角色分配说话人编号。
- **组合参考**。点击录音名称选用，点 ＋ 添加第二条。已有两条或更多时，再点名称只追加，重复点击不会移除。点台词上方的下拉查看、试听或逐条移除，点「清空参考」全部取消。点「存为预设」可命名并选存采样参数。在左侧「声音预设」搜索、切换预设。预设关联原录音，沿用更新后的原话，删除录音也会删除引用它的预设。最多 16 段，实际可用数量受上下文和请求大小限制。
- **编辑预设与撤销**。在「声音预设」点「编辑」，增减参考或调整采样参数，保存会更新原预设。Ctrl+Z 可撤销参考选择或上一次录音记录删除。输入框内保留文字撤销。每条生成记录直接显示带标签的完整台词、按顺序排列的参考和种子。
- **本地性能排查**。启动服务前设置 `FD3_UI_TRACE=1`，启动后 20 分钟内工作台会把操作类型、界面区域和耗时批量写入本机服务的标准错误流（标记为 `UI_TRACE`）。记录不包含台词、录音名或音频。可点「停止记录」提前结束。日常使用无需设置。
- **批量试听**。一次生成 1、3、5 条或自定义 1–20 条，在「设置 → 生成与播放」开启首条试听，调整当前台词采样参数、默认条数和提交后种子策略。记录右侧的「…」可以沿用原台词、参考和采样设置再抽 3 条，不影响正在编辑的稿件。
- **批量配音**。点「导入台词」粘贴文本或打开 TXT、Markdown、CSV/TSV、JSON/JSONL、SRT/VTT/ASS。自动识别格式后核对预览，再按角色分配声音，每句可以生成 1–20 条。左侧点选参考只更改当前句。「分配声音」默认勾选「覆盖逐句手动设置」，取消勾选可保留手动换声的句子。已有录音保留。左侧可按目录筛选、换参考和插入表达标签。点「连续试听」从当前句开始播放，也可勾选「生成后连听」。例如分两行写 `小雨：到了。` 和 `小林：到了。`，相同台词也能分别选版。刷新前请保存台词修改。台词本和已生成版本保存在本地音频库，可续跑、连听选中版本。ZIP 包含分句 WAV、合并 WAV 和按实际音频与句间停顿计时的 SRT，原字幕时间保留在 metadata.json。「多角色连续生成」的整段录音挂在起始句下，单独下载。
- **设置 → 推理引擎**。智能预热会在空闲时依次处理最近选择的参考组合，优先当前选择。随时可以点击生成，后台任务会让出资源。超过约 8.9 秒的录音跳过自动预热，仍可主动生成。也可选「只预热当前选中的参考」或关闭。点「保存偏好」保存启动预热和显存常驻等偏好到本地参考目录。Windows 可打开模型目录，放入官方权重后刷新模型列表。生成后还能查看最近一次首段实际剩余的上下文位置。
- **设置 → 参考与导出**。支持暂停后台转写、配置 JSONL 的音频和台词字段、按路径或文件名匹配、定制单条 WAV 下载文件名。文件名模式跳过同名歧义项。
- **重新加载引擎**。整合包自动预热，默认只加载一路。桌面自动模式在显存允许时给桌面和参考处理留出约 1.25 GiB，批量时按余量共享权重，混合推理最多 2 路，全驻留最多 8 路。余量不足时顺序生成。选「仅单路」可用原生最大显存规划，固定并行可在指定总预算下提前分配多路。可切换 CPU、上下文长度及同目录或已注册的标准 Q4_K / Q8_0 文件。设置在本次服务中生效。使用 `--voices-dir`、固定释放策略或突发调度的服务不开放工作台切换。
- **记录保留**。队列在当前标签页运行，刷新或关闭会中断未完成的任务。生成记录和收藏保存在当前浏览器的本机地址下，换浏览器、端口或清理网站数据后可能看不到，请及时导出。

点击**预热**会用当前音色静默合成一小段语音，保留上次试听。页面顶部显示引擎状态。CUDA 会话默认常驻显存，可切换为空闲 60 秒后释放。启动时显式指定 `--idle-seconds` 会锁定服务的显存策略。

如果只有录音，使用 Python 版时执行 `python -m pip install -U "faster-drama3[server,asr]"`，启动服务时加上 `--asr`。选择一段 30 秒以内的 WAV，原文留空就会自动转写。也可以先点「本地转写」，核对后再生成。有原稿时直接填写即可，服务会跳过识别。

转写由 FunAudioLLM 的 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) 在 CPU 上完成。启用 `--asr` 后，首次转写时才加载识别模型。服务会把 [sherpa-onnx 的 INT8 版模型和词表](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) 下载到 `FD3_HOME` 下。离线使用可传 `--asr 目录`，目录中放上述版本的 `model.int8.onnx`、`tokens.txt`。音频只在本机处理。

[下载 Windows WebUI 整合包](https://github.com/Creeper5261/faster-drama3/releases/download/v0.1.2/FD3-WebUI-Windows-Download.zip)，解压后双击 **启动配音.cmd**。可直接选择已有 GGUF，或在页面中下载模型。

### 多个应用共用服务

笔记本上同时生成两条语音，只需启动一个服务，让两个客户端连接同一地址。更看重首包延迟时，建议用单路。

```sh
fd3-server -m drama-3 --positions 512 --compact-tower --vram 4G --sessions 2
```

**GPU 组批** · 显存能容纳全部专家时，可以让多个会话合并执行已就绪的解码步骤。CPU 和 GPU 混合推理时，请保持 `FD3_DECODE_BATCH` 未设置。

```sh
FD3_DECODE_BATCH=8 fd3-server -m drama-3 --positions 512 --compact-tower --sessions 8 --max-queue 16 --max-queue-wait-ms 10000
```

专家全部驻留显卡且至少三路正在解码时才会尝试组批。各客户端可以发送固定的请求头，例如 `X-FD3-Client: editor-1`，让等待期限相近的用户轮流获得空闲会话。该标识只供排队调度使用，不提供身份认证，也不会抢占正在生成的会话。

## 性能实测

[按显卡查看实测](docs/hardware.md) · [测速方法与指标说明](docs/benchmark.zh-CN.md)

**单张 RTX 4090 八路并发** · HTTP 流式输出，共享一份全驻留模型，紧凑 Tower，每路 1792 个位置，最大合批宽度 8。以下为源码构建实测，统计所有客户端合计吞吐，包含请求处理和音频传输。

| 负载 | 完成请求 | 总吞吐 | 首包中位数 |
|---|---:|---:|---:|
| 同一长文同时生成八条 | 8/8 | **17.09×** | 716 ms |
| 轮换已缓存角色 | 24/24 | **15.03×** | 87 ms |
| 多用户混合到达，含排队 | 312/312 | **13.69×** | 2303 ms |

长文测试约 20 秒生成合计 335 秒音频。混合负载的首包包含等待其他用户完成的时间。交互场景建议限制队列长度，或为新请求留出空闲会话。

在 Windows 上，RTX 4060 Laptop 使用 4 GiB 显存方案，预热后用 **17.3 秒生成 32.3 秒语音**（9 次单路短句请求）。下表中，4060 Laptop 的四组双路数据来自同机复测，单路和 4090 数据沿用早期版本的结果。测试均关闭 SSD 模式。

| RTX 显卡 · 系统 | 配置 | 单路整句 | 单路稳态 | 双路总吞吐 | 单路首包¹ | 单路显存² |
|---|---|---:|---:|---:|---:|---:|
| 4060 Laptop · Windows | 4 GiB | 1.87× | 2.06× | **2.28×** | 168 ms | 3,938 MiB |
| 4060 Laptop · Windows | 6 GiB | 2.10× | 2.30× | **2.45×** | 163 ms | 5,973 MiB |
| 4060 Laptop · WSL2 | 4 GiB | 1.83× | 1.99× | **2.23×** | 181 ms | 3,970 MiB |
| 4060 Laptop · WSL2 | 6 GiB | 2.01× | 2.19× | **2.41×** | 165 ms | 5,996 MiB |
| 4090 · Linux | 专家全驻留 | 7.55× | 8.09× | **10.35×** | 33 ms | 20,797 MiB |

**1× 表示实时。** 整句从处理输入计到音频生成完毕，稳态只统计首包之后的音频和耗时。首包取第一段非空音频的到达时间。新增显存为整卡采样峰值减去启动前基线。 ¹ 预热后首包中位数。² 推理新增显存。

**Q4_K 还是 Q8_0？** 用同一版引擎在 Windows 上对照，4060 Laptop 分配 6 GiB 显存时，单路稳态分别为 **2.37× 和 1.73×**。双路实时播放推荐 Q4_K。按 200 毫秒起播缓冲估算，Q8_0 的 12 次请求中有 8 次中途耗尽缓冲，Q4_K 为 0 次。4090 分配 22 GiB 时，Q4_K 和 Q8_0 的单路稳态分别为 8.13× 和 4.82×。[同条件实测](docs/benchmark.zh-CN.md#专家量化对照)

**进程工作集限制为 16 GiB 时**，RTX 4060 Laptop 在 4 GiB 显存预算下跑出 **整句 1.86×、稳态 2.09×**，首包中位数为 165 ms。开启 [SSD 缓存](#可选低内存模式)后，工作集峰值从 16.0 降至 13.5 GiB，整句 1.56×、稳态 1.80×。两种模式均用 Windows RC4 测了 6 次热请求。实机装有 48 GB 内存，Windows 仍可用进程限额外的内存缓存模型文件。

### 一键测速与提交结果

完成[快速开始](#快速开始)后，在任意可写目录运行以下命令。

```sh
fd3 bench -m drama-3 --vram 4G --compact-tower --positions 512 --brief --community fd3-bench.md
```

默认按 **4 GiB、单路** 测试冷启动、预热和热态，共 13 次请求，自动记录硬件、首包、实时倍率和资源占用。已有 GGUF 可把 `drama-3` 换成文件路径。

打开生成的 **`fd3-bench.md`**，检查后将全文粘贴到 [GitHub Issue](https://github.com/Creeper5261/faster-drama3/issues/new?title=%5BBench%5D%20)，标题可用 `[Bench] RTX 4060 Laptop · Windows · 4 GiB`。命令不会自动上传。请保留三个阶段的表格，原始 JSON、音频和模型留在本地。

[双路测速与结果解读](docs/benchmark.zh-CN.md#本地测速)

### 复现并发测试

两个会话共享模型权重，各自保留生成状态。**双路总吞吐**等于两路生成的音频总时长除以实际耗时。

| RTX 显卡 · 系统 | 配置 | 请求数 | 双路总吞吐 | 首包中位数 | 新增显存 |
|---|---|---:|---:|---:|---:|
| 4060 Laptop · Windows | 4 GiB | 24 | 2.28× | 251 ms | 3,976 MiB |
| 4060 Laptop · Windows | 6 GiB | 24 | 2.45× | 238 ms | 6,011 MiB |
| 4060 Laptop · WSL2 | 4 GiB | 24 | 2.23× | 244 ms | 4,489 MiB |
| 4060 Laptop · WSL2 | 6 GiB | 24 | 2.41× | 228 ms | 6,014 MiB |
| 4090 · Linux | 专家全驻留 | 12 | 10.35× | 57 ms | 21,004 MiB |

4060 Laptop 使用 [`42162b6`](https://github.com/Creeper5261/faster-drama3/commit/42162b68efd887a4f2446628faf9d81963e371e2) 的中英短句测试。每档独立启动两次，每次跑 1 条冷启动请求、12 条预热请求和 12 条热态请求。两轮共 24 条热态请求用于计算吞吐和首包中位数。4090 沿用此前通过原生接口测得的 6 对并发请求结果。

笔记本的新增显存取两轮全程的整卡最大增量，包含其他进程的影响。WSL2 从挂载的 Windows 盘读取同一份 GGUF。在 WSL2 的 4 GiB 档，预热时整卡增量达到 4,489 MiB，热态峰值为 4,067 MiB。

注册模型后，等 GPU 空闲时在仓库根目录依次运行以下命令，查看报告 **Hot** 行的 **Aggregate x**。复测时请换用新的报告文件名。

```sh
fd3 bench -m drama-3 --compact-tower --positions 512 --vram 4G --sessions 2 --clients 2 --repeat 4 --seed 17 --community paired-4g.md
fd3 bench -m drama-3 --compact-tower --positions 512 --vram 6G --sessions 2 --clients 2 --repeat 4 --seed 17 --community paired-6g.md
```

在 Linux 上运行下面的命令，查看八路短句总吞吐 `throughput_x`。

```sh
FD3_DECODE_BATCH=8 fd3 bench -m drama-3 --positions 1792 --compact-tower --sessions 8 --clients 8 --repeat 8 --report eight.json
```

[复现 4090 表格中的三种 HTTP 负载](docs/runtime.md#replay-the-eight-stream-http-benchmarks) · 长文八路、缓存角色轮换和 312 次混合请求需要参考音频和长文。上面的快速检查只使用短句。

[执行原理](docs/performance.md) · [测试方法与资源占用](docs/benchmark.zh-CN.md) · [运行配置](docs/runtime.md) · [C 流式接入](docs/streaming.md)

<details>
<summary>参考复用、长文和测试条件</summary>

参考换句测 3 次，复用已编码的参考和已缓存的前缀。长文为单次连续生成 140 字，输出 34 秒。两组在笔记本上使用 4 GiB 方案，4090 使用专家全驻留。

| RTX 显卡 · 系统 | 配置 | 整句 | 稳态 | 首包中位数 | 新增显存 |
|---|---|---:|---:|---:|---:|
| 4060 Laptop · Windows | 参考换句 | 1.75× | 1.95× | 177 ms | 3,977 MiB |
| 4060 Laptop · WSL2 | 参考换句 | 1.79× | 1.96× | 191 ms | 3,994 MiB |
| 4090 · Linux | 参考换句 | 6.21× | 6.61× | 35 ms | 20,822 MiB |
| 4060 Laptop · Windows | 长文 | 1.77× | 1.93× | 1,656 ms | 3,973 MiB |
| 4060 Laptop · WSL2 | 长文 | 1.92× | 2.00× | 722 ms | 3,987 MiB |
| 4090 · Linux | 长文 | 6.46× | 6.77× | 250 ms | 20,891 MiB |

测试使用 Q4_K 专家权重和紧凑 Tower。短句为无参考单路生成，预热后将两句中文和一句英文重复三轮。种子依次为 17、901、17，温度 0.7，top-k 30，top-p 0.7。计时不含加载模型与文件写入。

RTX 4060 Laptop 8 GB 搭配 i7-13650HX、48 GB 内存，使用 Windows 11 或 WSL2 和校准后的专家布局。RTX 4090 24 GB 搭配 Xeon Silver 4316，运行 Linux。[在自己的设备上测速](#一键测速与提交结果)。

</details>

## Windows 快速开始

请解压到新的可写目录。首次拖入模型时会自动从上游下载运行库，校验 SHA-256 后安装到当前目录。也可先双击 `Setup.cmd`。模型和录音需自备。

1. 解压 Windows x64 CUDA 13 版本，保留目录结构。
2. 把兼容的单文件 Drama-3 GGUF 拖到 `bin\fd3-first-run.cmd` 上。脚本会检查模型、生成试听并显示保存位置。
3. 想换成自己的台词，在 `bin` 目录打开 PowerShell。以下命令假设模型名为 `drama3.gguf`，也可以直接填现有模型的路径。

```powershell
.\faster-drama3.exe -m .\drama3.gguf -t "末班车七点就开了，我们还有五分钟。" --seed 17 --vram-mib 4096 --compact-tower -o hello.wav
```

输出为 44.1 kHz 单声道 PCM16 WAV。无需另装 WSL、PyTorch、Python 或 CUDA Toolkit。

离线安装可按 `runtime.lock.json` 下载原文件，保留文件名，再运行 `Setup.cmd -Cache "依赖目录"`。

### 准备模型

已有模型可以直接复用。请选择包含主干、全部专家、语音塔和编解码器的单文件 GGUF。拆分的主模型和投影文件无法直接使用。

运行以下命令下载并校验 [Drama-3 GGUF](https://huggingface.co/dat218/faster-drama3-GGUF)。中断后重复执行 `fetch` 即可续传。

```powershell
.\fd3.exe model info
.\fd3.exe model fetch .\drama3.gguf
.\fd3.exe model check .\drama3.gguf --verify
```

`--verify` 会检查指定版本的文件摘要。验证其他兼容文件时去掉这个选项。

### 用参考录音配音

选择一段有权使用的录音。`--ref-text` 填录音里的原话，`-t` 填要生成的新台词。

```powershell
.\faster-drama3.exe -m .\drama3.gguf --ref-wav .\ref.wav --ref-text "你还在吗？" -t "我给你留了个座位。" --seed 17 --compact-tower --vram-mib 4096 -o take.wav
```

## 多角色剧本配音

连续生成时建议保持服务运行，让多条台词共享模型。在 `bin` 下新建 `voices` 文件夹，放入同名的录音和 UTF-8 转写文件，例如 `narrator.wav` 和 `narrator.txt`。文件名去掉扩展名就是角色名。只用默认声音时可省略 `--voices-dir`。

```powershell
.\fd3-server.exe -m .\drama3.gguf --voices-dir .\voices --vram 4G --compact-tower --positions 512
```

在 `bin` 下再打开一个 PowerShell 窗口。将以下内容以 UTF-8 保存为 `script.jsonl`，每行一条台词。

```jsonl
{"input":"站台上已经空无一人。","voice":"narrator","seed":17}
{"input":"等等！你忘了拿票。","voice":"default","seed":901}
```

```powershell
.\fd3.exe batch --port 8000 script.jsonl -o takes --resume
```

每条台词按行号生成 WAV 和回执。单角色也可以用每行一句的 UTF-8 文本。用 `--resume` 续跑时，保持服务实例、已完成的台词、角色录音和参数（包括种子和本地推理的 `--positions`）不变。删改已完成的台词或更换配置后，请换个输出目录，保留原录音。

## 接入已有应用

| 应用 | 设置项 | 填写内容 |
| --- | --- | --- |
| Open WebUI | OpenAI TTS 基础地址 | `http://127.0.0.1:8000/v1` |
| SillyTavern | OpenAI 兼容语音接口 | `http://127.0.0.1:8000/v1/audio/speech` |
| 自研应用 | 模型 / 声音 | `drama-3` / `default` 或已注册的角色名 |

第一次接入时，Open WebUI 的声音填 `default`。在 SillyTavern 的 **Available Voices** 里填 `default`，再把它分配给角色。`alloy` 等名称需要先注册才能用。

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/audio/voices
$body = @{ model="drama-3"; input="准备好再来一遍了吗？"; voice="default"; response_format="wav"; speed=1.0 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:8000/v1/audio/speech -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile take2.wav
```

目前语速使用 1.0。服务默认仅监听本机回环地址，没有身份认证，请勿暴露到公网。容器内的回环地址指向容器自身。

**长台词。** 通过 HTTP 请求 WAV、MP3 或使用 `pool.save()`、`fd3 batch` 时，FD3 会扣除提示和参考录音占用的空间，预估剩下的上下文能读多长。长文会提前分段，相邻短句尽量一起读。触及上限时只拆短当前段重试。没有指定声音时，直接复用首段生成的音频码作参考。

拆开的台词会保留说话人标签和 `[pause]` 等提示，`<whisper>别出声</whisper>` 这样的片段不会被拆开。多人对白建议为每位角色提供参考录音，并在每份参考文本开头标明对应的 `<|speaker:N|>`。每个文件上限为 4096 帧（约 190 秒）。遇到 HTTP 422 时，请缩短台词或调大 `--positions`。

工作台的「边生成边播放」使用同一套长文分段逻辑。批量配音开启「自动连听」后，每句试听本轮第一条，按文稿顺序播放。生成进度领先播放较多时，后续录音按需从项目读取。点「停止试听」可继续后台生成。

工作台对至多 32 个字符的短句检查开头的近静音，显式停顿等提示可跳过检查。正常发声立即放行，安静开头会暂存至检测到声音。连续约 1.49 秒仍近乎全静音，或整句只生成静音时，工作台在播放前自动换种子重试一次，记录中显示原种子与实际种子。「设置 → 生成与播放 → 静音时自动换种重试」默认开启。选择固定种子或关闭开关后，遇到持续静音直接停止并保留原种子。它不能判断漏字或读错。普通 CLI 和未请求保护的 API 调用沿用原有行为。

长文首段从第一包音频开始播放。后续分段会参考前面实际语速，播放余量充足时可以在发送前重试超限的段落，余量降到半秒时立即继续流式发送。已发送的段落若超限，整条录音会标为未完成，可点击「重试」使用完整生成。HTTP 客户端可在 PCM 请求中同时传入 `X-FD3-Complete: 1` 和 `X-FD3-Progressive: 1`，省略 `max_frames`。请检查响应头 `X-FD3-Complete: 1` 和传输是否正常结束。中途断开时应丢弃整条录音。

普通实时 PCM 和显式设置 `max_frames` 的试听保留原有限制。可查看 `X-Finish` 判断是自然结束（`eos`）还是达到上限（`limit`），PCM 的标记在响应尾部。

## 硬件与测速

CPU 需支持 x86-64、AVX2、FMA 和 F16C。

**使用 WSL 2 时，建议把 GGUF 放在 Linux 文件系统里。** FD3 默认通过内存映射按需读取权重。从挂载的 Windows 盘加载模型时，Linux 缓存里缺少的权重页要跨系统读取，冷启动慢一些很正常。内存紧张时，已经读过的页也可能被回收，生成过程中就得重新读取。[如何判断模型存放位置的影响](docs/benchmark.zh-CN.md#wsl-2-与模型位置)

4 GiB 是引擎的显存预算，需另外给桌面、驱动和其他程序留出余量。Q4_K 建议配备 32 GB 系统内存，Q8_0 的笔记本测试使用了 48 GB 内存。16 GB 机器可能频繁换页。首条请求包含模型预热，首次使用新参考还需编码录音并处理前缀。

Windows 0.1.2 ZIP 用户可把 GGUF 拖到 `bin\fd3-bench.cmd` 做快速检查。要生成可提交的三阶段报告，请用[一键测速](#一键测速与提交结果)。参考录音、文本和生成音频共用上下文额度，长剧本建议按句切分。

## 源码构建

Linux x86-64 需要 CMake 3.20 或更新版、C++20 编译器、OpenMP、稳定版 Rust 和 Cargo。NVIDIA 构建还需要支持 C++20 的 CUDA Toolkit 和 cuBLAS。按显卡计算能力设置架构。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFD3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/faster-drama3 -m drama3.gguf -t "你好。" --compact-tower --vram-mib 4096 -o hello.wav
```

构建 CPU 参考版本时省略两项 CUDA 配置，生成时去掉显卡参数。使用可选的 Python 工具时，在虚拟环境中运行 `python -m pip install '.[server]'`，再将 `FD3_LIBRARY` 指向构建出的动态库。

### 可选低内存模式

Windows 版提供单会话 SSD 专家缓存，默认关闭。

自行编译 Windows CUDA 版时添加 `-DFD3_SSD_LAB=ON`，然后在可执行文件目录新开 PowerShell 窗口运行以下命令。预算只约束保留的专家数据，整机还需额外内存。

```powershell
$env:FD3_SSD_MAPPED = "3"
$env:FD3_SSD_MIB = "9216"
$env:FD3_SSD_EXCLUSIVE = "1"
$env:FD3_SSD_PREFIX = "1"
.\faster-drama3.exe -m .\drama3.gguf -t "我们再录一遍。" --vram-mib 4096 --compact-tower -o low.wav
```

此模式直接使用原 GGUF。如需显式直读，可用 [pack_experts.py](bench/pack_experts.py) 生成无损专家包，将 `FD3_SSD_DIR` 指向生成目录。关闭该窗口即可撤销设置。

## 许可

引擎代码采用 [MIT](LICENSE) 许可。Drama-3 权重及量化版本适用 [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)。商用前请查看第 III 节。向第三方提供符合协议定义的托管服务需要单独取得书面许可。向他人提供语音生成功能时，须以有约束力的条款落实第 IV(b) 节或更严格的使用限制。录音与第三方运行库另有使用条款。
