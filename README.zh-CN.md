# faster-drama3

[English](README.md) · **简体中文**

在本机运行 Fish Audio Drama-3。输入一句台词生成 WAV，给整段剧本分角色配音，或把已有应用的语音合成地址指向本地服务。

Built with Fish Audio.

引擎保留每层全部 256 个路由专家。常用专家驻留在显卡上，其余由 CPU 执行。你可以按显存余量设定预算，无需裁剪模型。命令行、Python SDK 和 HTTP 服务共用同一套 C++ 推理实现。

[性能实测](#性能实测) · [Windows 预览版](https://github.com/Creeper5261/faster-drama3/releases/tag/v0.1.0-rc.2) · [模型下载](https://huggingface.co/Jmica/Drama-3-GGUF) · [源码构建](#源码构建)

## 性能实测

在 Windows 上，RTX 4060 Laptop 使用 4 GiB 显存方案，预热后共用 **17.3 秒生成 32.3 秒语音**（9 次短句请求）。以下为早期版本的通用基座实测，未开启 SSD 模式。

| RTX 显卡 · 系统 | 配置 | 整句 | 稳态 | 首包中位数 | 新增显存 |
|---|---|---:|---:|---:|---:|
| 4060 Laptop · Windows | 4 GiB | 1.87× | 2.06× | 168 ms | 3,938 MiB |
| 4060 Laptop · Windows | 6 GiB | 2.10× | 2.30× | 163 ms | 5,973 MiB |
| 4060 Laptop · WSL2 | 4 GiB | 1.83× | 1.99× | 181 ms | 3,970 MiB |
| 4060 Laptop · WSL2 | 6 GiB | 2.01× | 2.19× | 165 ms | 5,996 MiB |
| 4090 · Linux | 专家全驻留 | 7.55× | 8.09× | 33 ms | 20,797 MiB |

**1× 表示实时。** 整句从处理输入计到音频生成完毕，稳态只统计首包之后的音频和耗时。首包取第一段非空音频的到达时间。新增显存为整卡采样峰值减去启动前基线。

[执行原理](docs/performance.md) · [测试方法与资源占用](docs/benchmark.md) · [运行配置](docs/runtime.md) · [C 流式接入](docs/streaming.md)

<details>
<summary>参考复用、长文、双路和测试条件</summary>

参考换句测 3 次，复用已编码的参考和已缓存的前缀。长文为单次连续生成 140 字，输出 34 秒。两组在笔记本上使用 4 GiB 方案，4090 使用专家全驻留。

| RTX 显卡 · 系统 | 配置 | 整句 | 稳态 | 首包中位数 | 新增显存 |
|---|---|---:|---:|---:|---:|
| 4060 Laptop · Windows | 参考换句 | 1.75× | 1.95× | 177 ms | 3,977 MiB |
| 4060 Laptop · WSL2 | 参考换句 | 1.79× | 1.96× | 191 ms | 3,994 MiB |
| 4090 · Linux | 参考换句 | 6.21× | 6.61× | 35 ms | 20,822 MiB |
| 4060 Laptop · Windows | 长文 | 1.77× | 1.93× | 1,656 ms | 3,973 MiB |
| 4060 Laptop · WSL2 | 长文 | 1.92× | 2.00× | 722 ms | 3,987 MiB |
| 4090 · Linux | 长文 | 6.46× | 6.77× | 250 ms | 20,891 MiB |

双路共用同一模型。总吞吐按两路音频时长之和除以每对请求的实际耗时计算。

| RTX 显卡 · 系统 | 请求对数 | 双路总吞吐 | 新增显存 |
|---|---:|---:|---:|
| 4060 Laptop · WSL2 | 6 | 2.13× | 3,966 MiB |
| 4090 · Linux | 6 | 10.35× | 21,004 MiB |

测试使用 Q4_K 专家权重和紧凑 Tower。短句为无参考单路生成，预热后将两句中文和一句英文重复三轮。种子依次为 17、901、17，温度 0.7，top-k 30，top-p 0.7。计时不含加载模型与文件写入。

RTX 4060 Laptop 8 GB 搭配 i7-13650HX、48 GB 内存，使用 Windows 11 或 WSL2 和校准后的专家布局。RTX 4090 24 GB 搭配 Xeon Silver 4316，运行 Linux。[在自己的设备上测速](#硬件与测速)。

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

首次下载推荐 [Jmica V2](https://huggingface.co/Jmica/Drama-3-GGUF/tree/060acc8e5d9e5d16baf647c775dfe1a1438f5f35) 的 `drama-3-backbone-8bit-experts-Q4_K_S.gguf`。请先阅读[模型许可](https://huggingface.co/Jmica/Drama-3-GGUF/blob/060acc8e5d9e5d16baf647c775dfe1a1438f5f35/LICENSE)。下载中断后重复执行 `fetch` 即可续传。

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

每条台词按行号生成 WAV 和回执。单角色也可以用每行一句的 UTF-8 文本。重试时保持服务实例和已完成行不变。更换角色录音或重启服务后，改用新的输出目录。

## 接入已有应用

| 应用 | 设置项 | 填写内容 |
| --- | --- | --- |
| Open WebUI | OpenAI TTS 基础地址 | `http://127.0.0.1:8000/v1` |
| SillyTavern | OpenAI 兼容语音接口 | `http://127.0.0.1:8000/v1/audio/speech` |
| 自研应用 | 模型 / 声音 | `drama-3` / `default` 或已注册的角色名 |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/v1/audio/voices
$body = @{ model="drama-3"; input="准备好再来一遍了吗？"; voice="default"; response_format="wav"; speed=1.0 } | ConvertTo-Json
Invoke-WebRequest http://127.0.0.1:8000/v1/audio/speech -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile take2.wav
```

目前语速使用 1.0。服务默认仅监听本机回环地址，没有身份认证，请勿暴露到公网。容器内的回环地址指向容器自身。

## 硬件与测速

预览版在 Windows 11 和 RTX 4060 Laptop 8 GB 上做过实机验证。CPU 需支持 x64、AVX2、FMA 和 F16C，显卡驱动需兼容 CUDA 13。其余已编译架构尚未逐卡实测。

4 GiB 是引擎的显存预算，需另外给桌面、驱动和其他程序留出余量。完整模型建议配备 32 GB 系统内存。16 GB 机器可能频繁换页。首条请求包含模型预热，首次使用新参考还需编码录音并处理前缀。

```powershell
.\fd3.exe bench -m .\drama3.gguf --vram 4G --compact-tower --positions 512 --brief --report run01.json
```

也可以将模型拖到 `fd3-bench.cmd` 上。每次测速请使用新报告名。参考录音、文本和生成音频共用上下文额度，长剧本建议按句切分。

## 源码构建

Linux x86-64 需要 CMake 3.20 或更新版、C++20 编译器、OpenMP、稳定版 Rust 和 Cargo。NVIDIA 构建还需要支持 C++20 的 CUDA Toolkit 和 cuBLAS。按显卡计算能力设置架构，测试机为 89。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFD3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/faster-drama3 -m drama3.gguf -t "你好。" --compact-tower --vram-mib 4096 -o hello.wav
```

构建 CPU 参考版本时省略两项 CUDA 配置，生成时去掉显卡参数。使用可选的 Python 工具时，在虚拟环境中运行 `python -m pip install '.[server]'`，再将 `FD3_LIBRARY` 指向构建出的动态库。

### 可选低内存模式

Windows RC2 已包含单会话 SSD 专家缓存，默认关闭。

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

引擎代码采用 [MIT](LICENSE) 许可。Drama-3 权重及量化版本适用 [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)。商用前请查看第 III 节。向第三方提供符合协议定义的托管服务需要单独取得书面许可。录音与第三方运行库另有使用条款。
